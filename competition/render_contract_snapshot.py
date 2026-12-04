"""Render a dated read-only Numerai round contract snapshot as Markdown.

The JSON snapshot is the machine-readable source.  This renderer deliberately
only reports public round timing, target, payout configuration and release
gates; it never reads credentials or performs a mutation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt(value: Any) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def render_markdown(snapshot: dict[str, Any]) -> str:
    current = snapshot.get("current_round") or {}
    times = snapshot.get("current_round_times_cst") or {}
    payout = snapshot.get("payout_scores") or []
    gates = snapshot.get("gates") or {}
    lines = [
        "# Current Numerai Tournament Contract",
        "",
        "This is a dated, read-only contract snapshot. The active round API is authoritative; this document does not authorize upload, submission or staking.",
        "",
        f"- Retrieved UTC: `{_fmt(snapshot.get('retrieved_at_utc'))}`",
        f"- Retrieved Beijing time: `{_fmt(snapshot.get('retrieved_at_cst'))}`",
        f"- Authenticated API fields: `{_fmt(snapshot.get('authenticated'))}`",
        f"- Expected target: `{_fmt(snapshot.get('expected_target'))}`",
        "",
        "## Active Round",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Round | `{_fmt(current.get('number'))}` |",
        f"| Target | `{_fmt(current.get('target'))}` |",
        f"| Open | `{_fmt(times.get('openTime'))}` |",
        f"| Close | `{_fmt(times.get('closeTime'))}` |",
        f"| Staking close | `{_fmt(times.get('closeStakingTime'))}` |",
        f"| Resolve | `{_fmt(times.get('resolveTime'))}` |",
        "",
        "## Payout Scores",
        "",
        "| Display name | Score | Multiplier | Total days | Returns lag | Data delay |",
        "|---|---|---:|---:|---:|---:|",
    ]
    if payout:
        for score in payout:
            lines.append(
                f"| `{_fmt(score.get('displayName'))}` | `{_fmt(score.get('name'))}` | "
                f"{_fmt(score.get('defaultMultiplier'))} | { _fmt(score.get('totalScoreDays')) } | "
                f"{ _fmt(score.get('returnsLagDays')) } | { _fmt(score.get('dataDelayDays')) } |"
            )
    else:
        lines.append("| unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |")
    lines += [
        "",
        "## Release Gates",
        "",
        "| Gate | Status |",
        "|---|---|",
    ]
    for name, value in gates.items():
        lines.append(f"| `{name}` | **{_fmt(value)}** |")
    lines += [
        "",
        f"- Ready for release checks: **{_fmt(snapshot.get('ready_for_release_checks'))}**",
        "- Runtime and v6 upload-version fields require an authenticated read-only query when the public API omits them.",
        "",
        "## Blockers",
        "",
    ]
    blockers = snapshot.get("blockers") or ["none recorded"]
    lines.extend(f"- {item}" for item in blockers)
    lines += [
        "",
        "The snapshot is evidence for research and operations only. It must not be interpreted as a submission result or official score.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    snapshot = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(snapshot, dict):
        raise ValueError("contract snapshot must be a JSON object")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_markdown(snapshot), encoding="utf-8")
    print(json.dumps({"input": str(args.input), "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
