import json
import os
from pathlib import Path
import sys

import requests
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from collect import collect_companyfacts, collect_filing_documents, collect_submissions, main
from sec_client import RateLimiter, SECClient


class FakeResponse:
    def __init__(self, body, url, status_code=200):
        self.content = body
        self.url = url
        self.status_code = status_code
        self.headers = {"Content-Type": "application/json; charset=utf-8"}

    @property
    def text(self):
        return self.content.decode("utf-8")

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeSession:
    def __init__(self, payloads):
        self.payloads = payloads
        self.calls = []

    def get(self, url, *, headers, timeout):
        self.calls.append((url, headers, timeout))
        if url not in self.payloads:
            raise AssertionError(f"unexpected network request: {url}")
        return FakeResponse(self.payloads[url], url)


def make_client(tmp_path, payloads):
    session = FakeSession(payloads)
    client = SECClient(
        "Jupiter SEC Test contact@example.org",
        session=session,
        cache_dir=tmp_path / "cache",
        rate_limiter=RateLimiter(requests_per_second=8, clock=lambda: 0.0, sleep=lambda _: None),
    )
    return client, session


def columnar(rows):
    return {key: [row.get(key) for row in rows] for key in rows[0]}


def test_collect_submissions_writes_raw_pages_and_provenance(tmp_path):
    primary_url = "https://data.sec.gov/submissions/CIK0000000001.json"
    older_name = "CIK0000000001-submissions-001.json"
    older_url = f"https://data.sec.gov/submissions/{older_name}"
    recent = [
        {
            "accessionNumber": "0000000001-26-000001",
            "filingDate": "2026-01-02",
            "acceptanceDateTime": "2026-01-02T12:00:00.000Z",
            "form": "8-K",
        }
    ]
    older = [
        {
            "accessionNumber": "0000000001-20-000001",
            "filingDate": "2020-01-02",
            "acceptanceDateTime": "2020-01-02T12:00:00.000Z",
            "form": "10-Q",
        }
    ]
    payloads = {
        primary_url: json.dumps(
            {
                "name": "Example",
                "tickers": ["EXM"],
                "filings": {
                    "recent": columnar(recent),
                    "files": [{"name": older_name, "filingTo": "2020-01-02"}],
                },
            }
        ).encode(),
        older_url: json.dumps(columnar(older)).encode(),
    }
    client, session = make_client(tmp_path, payloads)
    output = collect_submissions(client, 1, start="2020-01-01", output_dir=tmp_path / "raw")
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert {row["form"] for row in rows} == {"8-K", "10-Q"}
    assert all(row["first_seen_at"].endswith("Z") for row in rows)
    assert all(row["conservative_available_at"] for row in rows)
    assert all(len(row["source_response_sha256"]) == 64 for row in rows)
    assert len(session.calls) == 2, "SECClient cache should avoid duplicate fetches"
    raw = output.parent / "raw" / "CIK0000000001.json"
    assert raw.exists()
    provenance = json.loads(raw.with_suffix(raw.suffix + ".provenance.json").read_text())
    assert provenance["source_uri"] == primary_url
    assert provenance["sha256"]


def test_collect_companyfacts_writes_exact_json_and_sidecar(tmp_path):
    url = "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"
    body = b'{"entityName":"Example","facts":{}}'
    client, session = make_client(tmp_path, {url: body})
    output = collect_companyfacts(client, "0000320193", output_dir=tmp_path / "raw")
    assert output.read_bytes() == body
    assert session.calls[0][0] == url
    sidecar = json.loads(output.with_suffix(output.suffix + ".provenance.json").read_text())
    assert sidecar["source_uri"] == url
    assert len(sidecar["sha256"]) == 64


def test_cached_response_keeps_first_seen_when_raw_output_is_rebuilt(tmp_path):
    url = "https://data.sec.gov/api/xbrl/companyfacts/CIK0000000001.json"
    client, _ = make_client(tmp_path, {url: b'{"entityName":"Example","facts":{}}'})
    first_path = collect_companyfacts(client, 1, output_dir=tmp_path / "raw")
    first_seen = json.loads(
        first_path.with_suffix(first_path.suffix + ".provenance.json").read_text()
    )["first_seen_at"]
    first_path.unlink()
    first_path.with_suffix(first_path.suffix + ".provenance.json").unlink()

    rebuilt = collect_companyfacts(client, 1, output_dir=tmp_path / "raw")
    provenance = json.loads(rebuilt.with_suffix(rebuilt.suffix + ".provenance.json").read_text())
    assert provenance["first_seen_at"] == first_seen
    assert provenance["from_cache"] is True


def test_cli_requires_sec_user_agent_and_accepts_cik_file(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    assert main(["collect-companyfacts", "--cik", "1", "--output-dir", str(tmp_path)]) == 2
    assert "SEC collection failed" in capsys.readouterr().err


def test_collect_documents_fetches_8k_202_exhibit_with_provenance(tmp_path):
    metadata = tmp_path / "filings.jsonl"
    pd.DataFrame(
        [
            {
                "cik": 1,
                "accessionNumber": "0000000001-24-000001",
                "form": "8-K",
                "items": "2.02",
                "primaryDocument": "current.htm",
                "source_uri": "https://sec.test/index",
            }
        ]
    ).to_json(metadata, orient="records", lines=True)
    compact = "000000000124000001"
    base = f"https://www.sec.gov/Archives/edgar/data/1/{compact}"
    index_url = f"{base}/0000000001-24-000001-index.htm"
    exhibit_url = f"{base}/release.htm"
    index_body = b'<table class="tableFile"><tr><td>1</td><td>EX-99.1</td><td>Earnings release</td><td><a href="/Archives/edgar/data/1/x/release.htm">release.htm</a></td></tr></table>'
    client, session = make_client(
        tmp_path,
        {
            index_url: index_body,
            exhibit_url: b"<html><body>Revenue grew and guidance increased.</body></html>",
        },
    )

    output = collect_filing_documents(client, metadata, output_dir=tmp_path / "raw")
    result = pd.read_json(output, lines=True).iloc[0]
    assert result["document_source_uri"] == exhibit_url
    assert Path(result["document_path"]).read_bytes().startswith(b"<html>")
    assert len(result["document_sha256"]) == 64
    assert len(session.calls) == 2


def test_collect_documents_can_select_primary_filing_document(tmp_path):
    metadata = tmp_path / "filings.jsonl"
    pd.DataFrame(
        [
            {
                "cik": 1,
                "accessionNumber": "0000000001-24-000001",
                "form": "8-K",
                "items": "2.02",
                "primaryDocument": "current.htm",
            }
        ]
    ).to_json(metadata, orient="records", lines=True)
    compact = "000000000124000001"
    base = f"https://www.sec.gov/Archives/edgar/data/1/{compact}"
    primary_url = f"{base}/current.htm"
    client, session = make_client(tmp_path, {primary_url: b"<ix:nonNumeric name='dei:TradingSymbol'>EXM</ix:nonNumeric>"})

    output = collect_filing_documents(
        client, metadata, output_dir=tmp_path / "raw", primary_documents=True
    )

    result = pd.read_json(output, lines=True).iloc[0]
    assert result["document_source_uri"] == primary_url
    assert len(session.calls) == 1


def test_collect_documents_supports_dated_batches_and_keeps_prior_manifest(tmp_path):
    metadata = tmp_path / "filings.jsonl"
    rows = [
        {
            "cik": 1,
            "accessionNumber": f"0000000001-24-00000{i}",
            "form": "8-K",
            "items": "2.02",
            "primaryDocument": f"release{i}.htm",
            "filingDate": f"2024-01-0{i}",
        }
        for i in range(1, 4)
    ]
    pd.DataFrame(rows).to_json(metadata, orient="records", lines=True)
    payloads = {}
    for row in rows:
        compact = row["accessionNumber"].replace("-", "")
        base = f"https://www.sec.gov/Archives/edgar/data/1/{compact}"
        payloads[f"{base}/{row['accessionNumber']}-index.htm"] = (
            b'<table><tr><td>EX-99.1</td><td>Earnings release</td>'
            b'<td><a href="/Archives/edgar/data/1/x/exhibit.htm">exhibit.htm</a></td></tr></table>'
        )
        payloads[f"{base}/exhibit.htm"] = f"release {row['filingDate']}".encode()

    client, session = make_client(tmp_path, payloads)
    output = collect_filing_documents(
        client, metadata, output_dir=tmp_path / "raw", start="2024-01-02", end="2024-01-03", limit=1
    )
    first_batch = pd.read_json(output, lines=True)
    assert first_batch["filingDate"].tolist() == ["2024-01-02"]
    assert len(session.calls) == 2

    output = collect_filing_documents(
        client, metadata, output_dir=tmp_path / "raw", start="2024-01-02", end="2024-01-03", limit=1
    )
    second_batch = pd.read_json(output, lines=True)
    assert set(second_batch["filingDate"]) == {"2024-01-02", "2024-01-03"}
    assert len(session.calls) == 4

    output = collect_filing_documents(
        client, metadata, output_dir=tmp_path / "raw", start="2024-01-02", end="2024-01-03", limit=1
    )
    assert len(pd.read_json(output, lines=True)) == 2
    assert len(session.calls) == 4, "verified documents should not be fetched again"


def test_collect_documents_redownloads_when_document_hash_is_invalid(tmp_path):
    metadata = tmp_path / "filings.jsonl"
    pd.DataFrame(
        [
            {
                "cik": 1,
                "accessionNumber": "0000000001-24-000001",
                "form": "8-K",
                "items": "2.02",
                "primaryDocument": "current.htm",
            }
        ]
    ).to_json(metadata, orient="records", lines=True)
    compact = "000000000124000001"
    base = f"https://www.sec.gov/Archives/edgar/data/1/{compact}"
    index_url = f"{base}/0000000001-24-000001-index.htm"
    document_url = f"{base}/release.htm"
    index_body = (
        b'<table><tr><td>EX-99.1</td><td>Earnings release</td>'
        b'<td><a href="/Archives/edgar/data/1/x/release.htm">release.htm</a></td></tr></table>'
    )
    client, session = make_client(
        tmp_path,
        {index_url: index_body, document_url: b"<html>original</html>"},
    )
    output = collect_filing_documents(client, metadata, output_dir=tmp_path / "raw")
    record = pd.read_json(output, lines=True).iloc[0]
    Path(record["document_path"]).write_bytes(b"corrupted")

    collect_filing_documents(client, metadata, output_dir=tmp_path / "raw")
    assert len(session.calls) == 2, "the cache may serve the repair, but integrity must be restored"
    assert Path(record["document_path"]).read_bytes() == b"<html>original</html>"
