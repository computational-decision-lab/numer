"""Collect a read-only Numerai Classic submission and scorecard snapshot.

The scorecard deliberately keeps submission state separate from resolved
scores.  A hosted upload can be validated and executed without being selected
for the active round, and a selected 60-day submission can remain unresolved
for weeks.  This module records those states without treating offline BMC or
an upload trigger as official NMMC evidence.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable


TOURNAMENT = 8

STATUS_QUERY = """query {
  rounds(tournament: 8, limit: 1) {
    number target openTime closeTime closeStakingTime resolveTime
    roundScoreConfigs {
      name displayName isPayout defaultMultiplier
      totalScoreDays returnsLagDays dataDelayDays
    }
  }
  account {
    models { id name tournament }
  }
}"""

SUBMISSIONS_QUERY = """query($modelId: String) {
  submissions(modelId: $modelId) {
    id filename insertedAt selected tickersAcceptedCount tickersSubmittedCount
    round { number target openTime closeTime closeStakingTime resolveTime }
  }
}"""


def _json_value(value: Any) -> Any:
    """Convert NumerAPI datetime/date values into stable JSON primitives."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _number(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return float(value) if isinstance(value, float) else int(value)


def _round_number(row: dict[str, Any]) -> int | None:
    round_data = row.get("round") if isinstance(row.get("round"), dict) else row
    value = round_data.get("number") or round_data.get("roundNumber")
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def summarize_scorecard(
    *,
    model: dict[str, Any],
    current_round: dict[str, Any] | None,
    submissions: Iterable[dict[str, Any]],
    scores: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Build a JSON-safe scorecard from API-shaped rows.

    Score rows retain the API display name, version and scoring day.  The
    function does not infer NMMC from BMC.  A round is mature only when every
    score row for that round explicitly says it is resolved, while numeric
    rows with ``resolved=false`` remain visible as provisional observations.
    """
    submission_rows = []
    selected_rounds: set[int] = set()
    for raw in submissions:
        row = dict(_json_value(raw))
        number = _round_number(row)
        if number is not None:
            row["round_number"] = number
            if row.get("selected") is True:
                selected_rounds.add(number)
        accepted = _number(row.get("tickersAcceptedCount"))
        submitted = _number(row.get("tickersSubmittedCount"))
        row["coverage_fraction"] = (accepted / submitted) if submitted and accepted is not None else None
        submission_rows.append(row)

    score_rows = []
    score_rounds: dict[int, dict[str, Any]] = {}
    for raw in scores:
        row = dict(_json_value(raw))
        number = _round_number(row)
        if number is not None:
            row["round_number"] = number
            group = score_rounds.setdefault(number, {
                "round_number": number,
                "score_entry_count": 0,
                "score_value_count": 0,
                "resolved_score_entry_count": 0,
                "provisional_score_entry_count": 0,
                "scores": [],
            })
            resolved = row.get("resolved") is True
            value = _number(row.get("value"))
            group["score_entry_count"] += 1
            if value is not None:
                group["score_value_count"] += 1
                if not resolved:
                    group["provisional_score_entry_count"] += 1
            if resolved:
                group["resolved_score_entry_count"] += 1
            display_name = row.get("displayName") or row.get("display_name") or row.get("name")
            if display_name:
                group["scores"].append({
                    "display_name": str(display_name),
                    "value": value,
                    "version": row.get("version"),
                    "day": row.get("day"),
                    "date": row.get("date"),
                    "submission_id": row.get("submissionId"),
                    "resolved": resolved,
                })
        score_rows.append(row)

    for group in score_rounds.values():
        group["resolved"] = (
            group["score_entry_count"] > 0
            and group["resolved_score_entry_count"] == group["score_entry_count"]
        )
        group["score_status"] = (
            "resolved" if group["resolved"] else
            "provisional_pending" if group["score_value_count"] else
            "pending_or_unavailable"
        )
    score_round_list = [score_rounds[number] for number in sorted(score_rounds)]
    current = dict(_json_value(current_round or {}))
    current_number = _round_number(current)
    resolved_score_rows = [row for row in score_rows if row.get("resolved") is True]
    score_value_rows = [row for row in score_rows if _number(row.get("value")) is not None]
    provisional_score_rows = [
        row for row in score_rows
        if row.get("resolved") is not True and _number(row.get("value")) is not None
    ]
    mature_score_rounds = [
        number for number, group in sorted(score_rounds.items()) if group["resolved"]
    ]
    provisional_score_rounds = [
        number for number, group in sorted(score_rounds.items())
        if group["provisional_score_entry_count"] > 0
    ]
    if provisional_score_rows:
        official_score_status = "provisional_pending"
    elif resolved_score_rows:
        official_score_status = "resolved"
    else:
        official_score_status = "pending_or_unavailable"
    return {
        "scorecard_version": "classic-live-scorecard-v2",
        "read_only": True,
        "tournament": TOURNAMENT,
        "model": {
            "id": model.get("id"),
            "name": model.get("name"),
        },
        "current_round": current,
        "current_round_number": current_number,
        "submissions": submission_rows,
        "scores": score_rows,
        "round_summaries": score_round_list,
        "summary": {
            "submission_count": len(submission_rows),
            "selected_rounds": sorted(selected_rounds),
            "selected_round_count": len(selected_rounds),
            "score_entry_count": len(score_rows),
            "score_value_count": len(score_value_rows),
            "resolved_score_entry_count": len(resolved_score_rows),
            "provisional_score_entry_count": len(provisional_score_rows),
            "scored_rounds": sorted(score_rounds),
            "resolved_rounds": mature_score_rounds,
            "resolved_round_count": len(mature_score_rounds),
            "mature_score_rounds": mature_score_rounds,
            "mature_score_round_count": len(mature_score_rounds),
            "provisional_score_rounds": provisional_score_rounds,
            "provisional_score_round_count": len(provisional_score_rounds),
            "official_score_status": official_score_status,
            "offline_bmc_is_not_nmmc": True,
        },
    }


def _auth() -> tuple[str, str]:
    token = os.environ.get("NUMERAI_MCP_AUTH", "").strip()
    if token.startswith("Token "):
        token = token[6:]
    if "$" not in token:
        raise ValueError("NUMERAI_MCP_AUTH must contain a Numerai public/secret key pair")
    public_id, secret_key = token.split("$", 1)
    if not public_id or not secret_key:
        raise ValueError("NUMERAI_MCP_AUTH must contain a Numerai public/secret key pair")
    return public_id, secret_key


def collect_scorecard(api, model_name: str) -> dict[str, Any]:
    """Query one Classic model using read-only API calls."""
    response = api.raw_query(STATUS_QUERY, authorization=True)
    if response.get("errors"):
        raise RuntimeError("Numerai status query returned GraphQL errors")
    data = response.get("data") or {}
    models = [
        model for model in (data.get("account", {}).get("models") or [])
        if model.get("name") == model_name and model.get("tournament") == TOURNAMENT
    ]
    if len(models) != 1:
        raise RuntimeError("expected exactly one account Classic model with that name")
    model = models[0]
    submissions_response = api.raw_query(
        SUBMISSIONS_QUERY, {"modelId": model["id"]}, authorization=True
    )
    if submissions_response.get("errors"):
        raise RuntimeError("Numerai submission query returned GraphQL errors")
    submissions = (submissions_response.get("data") or {}).get("submissions") or []
    scores = api.submission_scores(model["id"], last_n_rounds=100)
    rounds = data.get("rounds") or []
    return {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        **summarize_scorecard(
            model=model,
            current_round=rounds[0] if rounds else None,
            submissions=submissions,
            scores=scores,
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.output.exists() and not args.overwrite:
        parser.error("output already exists; use a new path or explicit --overwrite")
    public_id, secret_key = _auth()
    from numerapi import NumerAPI

    api = NumerAPI(public_id=public_id, secret_key=secret_key, show_progress_bars=False)
    report = collect_scorecard(api, args.model_name)
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        parser.error(
            f"could not write scorecard to {args.output}: {exc}. "
            "Check the destination's free space and permissions, or choose a writable local path."
        )
    print(json.dumps({
        "output": str(args.output),
        "current_round": report["current_round_number"],
        "selected_rounds": report["summary"]["selected_rounds"],
        "resolved_rounds": report["summary"]["resolved_rounds"],
        "official_score_status": report["summary"]["official_score_status"],
        "score_value_count": report["summary"]["score_value_count"],
        "provisional_score_rounds": report["summary"]["provisional_score_rounds"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
