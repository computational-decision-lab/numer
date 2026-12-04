"""Audit inline-XBRL facts from locally retained SEC filing bytes.

This module is deliberately local-only.  It does not fetch SEC documents, use
CompanyFacts values as filing-version evidence, read Numerai labels, train a
model, or change a production model.  A fact is emitted only when its source
document exists locally, its bytes match the declared SHA-256, and the filing
is declared inline XBRL.  Non-inline filings are retained in a blocked
inventory; a primary HTML document is not treated as an XBRL instance merely
because it is marked ``isXBRL`` by SEC submissions metadata.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from lxml import etree
from lxml import __version__ as LXML_VERSION

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FACTS = ROOT / "local_research/sec_data_completion_20261113/strict_audit/ACCESSION_FACTS_AUDIT.parquet"
DEFAULT_FILINGS = ROOT / "example-scripts/signals/sec_fundamental/raw/sec-expanded-us100-annual/filing_documents.jsonl"
DEFAULT_OUTPUT = ROOT / "local_research/sec_data_completion_20261113/strict_audit"
PARSER_VERSION = f"inline-xbrl-tuple-audit-v1.0;lxml={LXML_VERSION};libxml2={'.'.join(map(str, etree.LIBXML_VERSION))}"
REVENUE_CONCEPTS = frozenset({
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
})
IX_FACTS = frozenset({"nonfraction", "nonnumeric", "fraction"})


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_name(tag: Any) -> str:
    text = str(tag or "")
    if "}" in text:
        text = text.rsplit("}", 1)[1]
    if ":" in text:
        text = text.rsplit(":", 1)[1]
    return text.lower()


def _attr(element: etree._Element, name: str) -> str | None:
    wanted = name.lower()
    for key, value in element.attrib.items():
        if _local_name(key) == wanted or str(key).lower() == wanted:
            return str(value) if value is not None else None
    return None


def _text(element: etree._Element | None) -> str:
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def _visible_text(element: etree._Element) -> str:
    """Collect visible inline text, excluding ix:exclude descendants."""
    chunks: list[str] = []

    def visit(node: etree._Element) -> None:
        if _local_name(node.tag) == "exclude":
            return
        if node.text:
            chunks.append(node.text)
        for child in node:
            visit(child)
            if child.tail:
                chunks.append(child.tail)

    visit(element)
    return " ".join("".join(chunks).split())


def _iter_children(element: etree._Element, name: str) -> Iterable[etree._Element]:
    for child in element.iter():
        if child is element:
            continue
        if _local_name(child.tag) == name.lower():
            yield child


def _parse_decimal(text: str, *, format_name: str | None = None, scale: str | None = None, sign: str | None = None) -> float | None:
    """Parse common SEC inline numeric lexical forms conservatively.

    The original text remains in ``value_text``.  A value that cannot be
    normalized is left null rather than guessed; this is an audit output, not a
    feature imputation step.
    """
    raw = text.strip()
    fmt = str(format_name or "").lower()
    if fmt.endswith(("zerodash", "fixedzero")) and raw in {"-", "--", "—", "–"}:
        return 0.0
    if not raw or raw.lower() in {"-", "--", "—", "–", "n/a", "na", "nil", "none"}:
        return None
    value = raw.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    value = value.replace(",", "").replace(" ", "")
    negative_parentheses = value.startswith("(") and value.endswith(")")
    if negative_parentheses:
        value = value[1:-1]
    trailing_minus = value.endswith("-")
    if trailing_minus:
        value = value[:-1]
    try:
        number = Decimal(value)
        if negative_parentheses or trailing_minus or str(sign or "").strip() == "-":
            number = -abs(number)
        if scale not in (None, "", "INF", "inf"):
            number *= Decimal(10) ** int(str(scale))
        return float(number)
    except (InvalidOperation, ValueError, OverflowError):
        return None


def _context_index(root: etree._Element) -> dict[str, dict[str, Any]]:
    contexts: dict[str, dict[str, Any]] = {}
    for context in (node for node in root.iter() if _local_name(node.tag) == "context"):
        context_id = _attr(context, "id")
        if not context_id:
            continue
        identifier = None
        identifier_scheme = None
        for node in _iter_children(context, "identifier"):
            identifier = _text(node)
            identifier_scheme = _attr(node, "scheme")
            break
        period_kind = None
        start = end = instant = None
        for node in _iter_children(context, "startdate"):
            start = _text(node); break
        for node in _iter_children(context, "enddate"):
            end = _text(node); break
        for node in _iter_children(context, "instant"):
            instant = _text(node); break
        if instant:
            period_kind = "instant"
        elif start or end:
            period_kind = "duration"
        dimensions: list[dict[str, str | None]] = []
        for node in _iter_children(context, "explicitmember"):
            dimensions.append({"kind": "explicit", "dimension": _attr(node, "dimension"), "member": _text(node)})
        for node in _iter_children(context, "typedmember"):
            dimensions.append({"kind": "typed", "dimension": _attr(node, "dimension"), "member": _text(node)})
        contexts[context_id] = {
            "context_id": context_id,
            "issuer_identifier": identifier,
            "issuer_scheme": identifier_scheme,
            "period_kind": period_kind,
            "period_start": start,
            "period_end": end,
            "period_instant": instant,
            "dimensions_json": json.dumps(dimensions, sort_keys=True, separators=(",", ":"), ensure_ascii=True),
        }
    return contexts


def _unit_index(root: etree._Element) -> dict[str, str | None]:
    units: dict[str, str | None] = {}
    for unit in (node for node in root.iter() if _local_name(node.tag) == "unit"):
        unit_id = _attr(unit, "id")
        if not unit_id:
            continue
        measures = [_text(node) for node in _iter_children(unit, "measure") if _text(node)]
        numerator = next((node for node in _iter_children(unit, "numerator")), None)
        denominator = next((node for node in _iter_children(unit, "denominator")), None)
        if numerator is not None or denominator is not None:
            value = f"{_text(numerator)}/{_text(denominator)}"
        else:
            value = ",".join(measures) if measures else None
        units[unit_id] = value
    return units


def _namespace_map(root: etree._Element) -> dict[str, str]:
    namespaces = {str(prefix): str(uri) for prefix, uri in (root.nsmap or {}).items() if prefix and uri}
    for key, value in root.attrib.items():
        key = str(key)
        if key.lower().startswith("xmlns:") and value:
            namespaces[key.split(":", 1)[1]] = str(value)
    return namespaces


def _continuation_index(root: etree._Element) -> dict[str, etree._Element]:
    return {
        identifier: node
        for node in root.iter()
        if _local_name(node.tag) == "continuation"
        for identifier in [_attr(node, "id")]
        if identifier
    }


def _fact_text(element: etree._Element, continuations: dict[str, etree._Element]) -> str:
    chunks = [_visible_text(element)]
    current = _attr(element, "continuedat")
    seen: set[str] = set()
    while current and current not in seen:
        seen.add(current)
        node = continuations.get(current)
        if node is None:
            break
        chunks.append(_visible_text(node))
        current = _attr(node, "continuedat")
    return " ".join(chunk for chunk in chunks if chunk).strip()


def _parse_document(path: Path, *, declared_hash: str, cik: str, accession: str, inline_declared: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    body_hash = sha256_file(path)
    hash_ok = body_hash == str(declared_hash).lower()
    result: dict[str, Any] = {
        "cik": str(cik).zfill(10), "accession": str(accession), "document_path": str(path),
        "declared_bytes_sha256": str(declared_hash), "bytes_sha256": body_hash,
        "bytes_hash_ok": bool(hash_ok), "inline_declared": bool(inline_declared),
        "parser_version": PARSER_VERSION, "parse_status": None, "fact_count": 0,
    }
    if not hash_ok:
        result["parse_status"] = "blocked_bytes_hash_mismatch"; return [], result
    try:
        # HTMLParser's supported keyword set differs across lxml releases;
        # network access is not performed by this local parser in any case.
        parser = etree.HTMLParser(recover=True, huge_tree=True, no_network=True)
        root = etree.fromstring(path.read_bytes(), parser)
    except (OSError, ValueError, etree.XMLSyntaxError) as exc:
        result["parse_status"] = f"blocked_parse_error:{type(exc).__name__}"; return [], result
    contexts = _context_index(root)
    units = _unit_index(root)
    namespaces = _namespace_map(root)
    continuations = _continuation_index(root)
    elements = [node for node in root.iter() if _local_name(node.tag) in IX_FACTS]
    result["detected_ix_fact_count"] = len(elements)
    if not inline_declared:
        result["parse_status"] = "blocked_non_inline_xbrl"
        return [], result
    if not elements:
        result["parse_status"] = "blocked_inline_declared_without_ix_facts"
        return [], result
    rows: list[dict[str, Any]] = []
    for element in elements:
        fact_type = _local_name(element.tag)
        context_id = _attr(element, "contextref")
        context = contexts.get(context_id or "", {})
        unit_ref = _attr(element, "unitref")
        raw_value = _fact_text(element, continuations)
        concept = _attr(element, "name")
        concept_prefix = concept.split(":", 1)[0] if concept and ":" in concept else None
        nil = str(_attr(element, "nil") or _attr(element, "xsi:nil") or "").lower() == "true"
        numeric = fact_type in {"nonfraction", "fraction"}
        value_numeric = None
        if numeric and not nil:
            if fact_type == "fraction":
                numerator = next((node for node in element.iter() if _local_name(node.tag) == "numerator"), None)
                denominator = next((node for node in element.iter() if _local_name(node.tag) == "denominator"), None)
                num = _parse_decimal(_text(numerator)); den = _parse_decimal(_text(denominator))
                value_numeric = (num / den) if num is not None and den not in (None, 0) else None
            else:
                value_numeric = _parse_decimal(raw_value, format_name=_attr(element, "format"), scale=_attr(element, "scale"), sign=_attr(element, "sign"))
        rows.append({
            "cik": str(cik).zfill(10), "accession": str(accession),
            "fact_type": fact_type, "concept": concept,
            "concept_namespace_uri": namespaces.get(concept_prefix or ""),
            "unit": units.get(unit_ref or ""), "unit_ref": unit_ref,
            "context_id": context_id, "period_kind": context.get("period_kind"),
            "period_start": context.get("period_start"), "period_end": context.get("period_end"),
            "period_instant": context.get("period_instant"),
            "issuer_identifier": context.get("issuer_identifier"), "issuer_scheme": context.get("issuer_scheme"),
            "issuer_matches_filing_cik": str(context.get("issuer_identifier") or "").lstrip("0") == str(cik).zfill(10).lstrip("0"),
            "dimensions_json": context.get("dimensions_json", "[]"),
            "value": value_numeric, "value_text": raw_value, "value_is_nil": nil,
            "format": _attr(element, "format"), "scale": _attr(element, "scale"),
            "sign": _attr(element, "sign"), "decimals": _attr(element, "decimals"),
            "bytes_sha256": body_hash, "declared_bytes_sha256": declared_hash,
            "bytes_hash_ok": True, "parser_version": PARSER_VERSION,
            "source_document_path": str(path), "parse_status": "parsed_inline_bytes_only",
            "version_verified": False,
            "revenue_concept": bool((concept or "").split(":")[-1] in REVENUE_CONCEPTS),
        })
    result["fact_count"] = len(rows)
    result["parse_status"] = "parsed_inline_bytes_only"
    return rows, result


def _resolve_path(raw: Any, raw_root: Path) -> Path:
    path = Path(str(raw))
    if path.is_absolute():
        return path.resolve()
    prefix = Path("signals/sec_fundamental/raw")
    if path.parts[: len(prefix.parts)] == prefix.parts:
        return (raw_root.parent / path.relative_to(prefix)).resolve()
    return (raw_root / path).resolve()


def audit_documents(facts_path: Path = DEFAULT_FACTS, filings_path: Path = DEFAULT_FILINGS, *, raw_root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    facts = pd.read_parquet(facts_path)
    candidates = facts.loc[facts["filing_document_path"].notna(), ["cik", "accession", "filing_document_path", "filing_document_sha256"]].drop_duplicates()
    filings = pd.read_json(filings_path, lines=True)
    filings["cik_key"] = filings["cik"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)
    filings["accession_key"] = filings["accessionNumber"].astype(str)
    candidates["cik_key"] = candidates["cik"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)
    candidates = candidates.rename(columns={"accession": "accession_key", "filing_document_path": "document_path", "filing_document_sha256": "declared_hash"})
    candidates["accession_key"] = candidates["accession_key"].astype(str)
    candidates = candidates.merge(filings[["cik_key", "accession_key", "isInlineXBRL", "document_path"]], on=["cik_key", "accession_key"], how="left", suffixes=("", "_metadata"))
    if raw_root is None:
        raw_root = filings_path.parent
    fact_rows: list[dict[str, Any]] = []
    document_rows: list[dict[str, Any]] = []
    for row in candidates.itertuples(index=False):
        path = _resolve_path(row.document_path, raw_root)
        if not path.is_file():
            document_rows.append({"cik": row.cik_key, "accession": row.accession_key, "document_path": str(path), "declared_bytes_sha256": row.declared_hash, "bytes_sha256": None, "bytes_hash_ok": False, "inline_declared": bool(row.isInlineXBRL), "parser_version": PARSER_VERSION, "parse_status": "blocked_missing_local_bytes", "fact_count": 0, "detected_ix_fact_count": 0})
            continue
        inline_declared = str(row.isInlineXBRL).strip().lower() in {"1", "1.0", "true"}
        rows, document = _parse_document(path, declared_hash=row.declared_hash, cik=row.cik_key, accession=row.accession_key, inline_declared=inline_declared)
        fact_rows.extend(rows); document_rows.append(document)
    facts_out = pd.DataFrame(fact_rows)
    docs_out = pd.DataFrame(document_rows)
    parsed_docs = docs_out.loc[docs_out.parse_status.eq("parsed_inline_bytes_only"), "accession"].nunique() if not docs_out.empty else 0
    summary = {
        "version": PARSER_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "network_access": False, "labels_read": False, "training_performed": False, "submission_performed": False,
        "candidate_accessions_with_declared_bytes": int(len(candidates)), "document_rows": int(len(docs_out)),
        "documents_hash_verified": int(docs_out.bytes_hash_ok.sum()) if not docs_out.empty else 0,
        "documents_parsed_inline": int(parsed_docs),
        "inline_fact_rows": int(len(facts_out)),
        "revenue_fact_rows": int(facts_out.revenue_concept.sum()) if not facts_out.empty else 0,
        "non_inline_blocked": int(docs_out.parse_status.eq("blocked_non_inline_xbrl").sum()) if not docs_out.empty else 0,
        "missing_bytes_blocked": int(docs_out.parse_status.eq("blocked_missing_local_bytes").sum()) if not docs_out.empty else 0,
        "version_verified_fact_rows": 0,
        "gates": {"local_bytes_hash_complete": bool(not docs_out.empty and docs_out.bytes_hash_ok.all()), "inline_tuple_audit_complete": bool(len(docs_out) == len(candidates) and docs_out.parse_status.eq("parsed_inline_bytes_only").all()), "quarterly_feature_ready": False, "selection_eligible": False},
        "decision": "XBRL_TUPLE_AUDIT_COMPLETE_QUARTERLY_FEATURE_BLOCKED",
        "blockers": ["version_verified remains false until facts are tied to the exact accession XBRL payload and validated for fiscal calendar/entity scope", "non-inline documents have no local XBRL instance in this cohort", "quarterly standalone selection and independent fiscal-calendar checks are not performed by this parser"],
    }
    return facts_out, docs_out, summary


def write_outputs(facts: pd.DataFrame, documents: pd.DataFrame, summary: dict[str, Any], output_dir: Path, *, overwrite: bool = False) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {"facts": output_dir / "XBRL_TUPLE_AUDIT.parquet", "documents": output_dir / "XBRL_DOCUMENT_AUDIT.csv", "blocked": output_dir / "XBRL_NONINLINE_BLOCKED.csv", "summary": output_dir / "XBRL_TUPLE_AUDIT.json", "report": output_dir / "XBRL_TUPLE_AUDIT.md"}
    if not overwrite and any(path.exists() for path in paths.values()):
        raise FileExistsError("refusing to overwrite XBRL tuple audit outputs")
    facts.to_parquet(paths["facts"], index=False)
    documents.to_csv(paths["documents"], index=False)
    documents.loc[documents.parse_status.str.startswith("blocked", na=False)].to_csv(paths["blocked"], index=False)
    summary = dict(summary); summary["artifacts"] = {key: str(value) for key, value in paths.items()}; summary["sha256"] = {key: sha256_file(value) for key, value in paths.items() if key not in {"report", "summary"}}
    paths["report"].write_text(_markdown(summary, documents), encoding="utf-8")
    summary["sha256"]["report"] = sha256_file(paths["report"])
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True), encoding="utf-8")
    return {key: str(value) for key, value in paths.items()}


def _markdown(summary: dict[str, Any], documents: pd.DataFrame) -> str:
    lines = [f"# XBRL Tuple Audit · {summary['created_utc'][:10]}", "", f"Decision: **{summary['decision']}**.", "", f"Candidate accessions with declared bytes: `{summary['candidate_accessions_with_declared_bytes']}`; hash-verified: `{summary['documents_hash_verified']}`; parsed inline: `{summary['documents_parsed_inline']}`; fact rows: `{summary['inline_fact_rows']}`.", "", "| Status | Documents |", "|---|---:|"]
    if not documents.empty:
        for status, count in documents.parse_status.value_counts().items(): lines.append(f"| `{status}` | {int(count)} |")
    lines += ["", "## Gates", "", "| Gate | Result |", "|---|---|"]
    for key, value in summary["gates"].items(): lines.append(f"| `{key}` | `{value}` |")
    lines += ["", "## Scope", "", "- Source is local filing bytes only; no network access was used.", "- `version_verified` is false for every row. CompanyFacts snapshots are not used as filing-version evidence.", "- Non-inline filings remain blocked even when SEC metadata reports `isXBRL=1`.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts", type=Path, default=DEFAULT_FACTS)
    parser.add_argument("--filings", type=Path, default=DEFAULT_FILINGS)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    facts, documents, summary = audit_documents(args.facts, args.filings, raw_root=args.raw_root)
    paths = write_outputs(facts, documents, summary, args.output, overwrite=args.overwrite)
    print(json.dumps({"summary": summary, "artifacts": paths}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
