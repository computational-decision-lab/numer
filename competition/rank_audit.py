"""Read-only snapshot of a Numerai Classic model rank and Top 1% reference."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any


TOURNAMENT = 8
LEADERBOARD_LIMIT = 25_000
METRIC_FIELDS = ("corj60Rep", "mmcRep", "bmcRep", "corr20V2Rep")
ROUND_QUERY = """query {
  rounds(tournament: 8, number: 0) {
    number target openTime closeTime closeStakingTime resolveTime
    roundScoreConfigs {
      name displayName isPayout defaultMultiplier
      totalScoreDays returnsLagDays dataDelayDays
    }
  }
}"""
ACCOUNT_QUERY = """query {
  account {
    username
    models { id name tournament }
  }
}"""


def parse_auth(value: str) -> tuple[str, str]:
    value = value.strip()
    if value.startswith("Token "):
        value = value[6:]
    if "$" not in value:
        raise ValueError("NUMERAI_MCP_AUTH must contain a Numerai public/secret key pair")
    public_id, secret_key = value.split("$", 1)
    if not public_id or not secret_key:
        raise ValueError("NUMERAI_MCP_AUTH must contain a Numerai public/secret key pair")
    return public_id, secret_key


def _quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1 - fraction) + ordered[upper] * fraction)


def summarize_leaderboard(rows: list[dict[str, Any]], top_fraction: float = 0.01) -> dict[str, Any]:
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")
    ranked = [row for row in rows if isinstance(row.get("rank"), int) and row["rank"] > 0]
    if not ranked:
        return {
            "entries_returned": len(rows), "ranked_entries": 0,
            "max_rank": None, "unique_rank_values": 0,
            "top_fraction": top_fraction, "top_rank_cutoff": None,
            "top_rank_entries": 0, "top_rank_metric_summary": {},
        }

    max_rank = max(row["rank"] for row in ranked)
    cutoff = max(1, math.ceil(max_rank * top_fraction))
    top = [row for row in ranked if row["rank"] <= cutoff]
    metric_summary = {}
    for field in METRIC_FIELDS:
        values = [float(row[field]) for row in top
                  if isinstance(row.get(field), (int, float)) and math.isfinite(float(row[field]))]
        metric_summary[field] = {
            "n": len(values),
            "p10": _quantile(values, 0.10),
            "median": _quantile(values, 0.50),
            "min": min(values) if values else None,
        }
    return {
        "entries_returned": len(rows),
        "ranked_entries": len(ranked),
        "max_rank": max_rank,
        "unique_rank_values": len({row["rank"] for row in ranked}),
        "top_fraction": top_fraction,
        "top_rank_cutoff": cutoff,
        "top_rank_entries": len(top),
        "top_rank_metric_summary": metric_summary,
    }


def _public_rank_by_name(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        str(row["username"]).casefold(): int(row["rank"])
        for row in rows
        if row.get("username") and isinstance(row.get("rank"), int)
    }


def _scored_round_count(scores: list[dict[str, Any]]) -> int:
    return len({score.get("roundNumber") for score in scores if score.get("roundNumber") is not None})


def collect_snapshot(api, *, include_account: bool = True) -> dict[str, Any]:
    leaderboard = api.get_leaderboard(limit=LEADERBOARD_LIMIT, offset=0)
    round_data = api.raw_query(ROUND_QUERY).get("data", {}).get("rounds") or []
    current_round = round_data[0] if round_data else None
    report: dict[str, Any] = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "tournament": TOURNAMENT,
        "current_round": current_round,
        "leaderboard": summarize_leaderboard(leaderboard),
        "account_models": None,
    }
    if not include_account:
        return report

    account = api.raw_query(ACCOUNT_QUERY, authorization=True).get("data", {}).get("account") or {}
    rank_by_name = _public_rank_by_name(leaderboard)
    own_models = [model for model in account.get("models", [])
                  if model.get("tournament") == TOURNAMENT]
    other_models = [model for model in account.get("models", [])
                    if model.get("tournament") != TOURNAMENT]
    models = []
    for model in own_models:
        model_id = model["id"]
        name = str(model.get("name", ""))
        scores = api.submission_scores(model_id, last_n_rounds=100, distinct_on_round=True)
        submissions = api.submission_ids(model_id)
        rank = rank_by_name.get(name.casefold())
        models.append({
            "model_name": name,
            "leaderboard_rank": rank,
            "ranked": rank is not None,
            "submission_count": len(submissions),
            "scored_round_count_last_100": _scored_round_count(scores),
        })
    report["account_models"] = {
        "classic_model_count": len(own_models),
        "other_tournament_model_count": len(other_models),
        "classic_models": models,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional path for the JSON snapshot")
    args = parser.parse_args(argv)
    try:
        public_id, secret_key = parse_auth(os.environ.get("NUMERAI_MCP_AUTH", ""))
        from numerapi import NumerAPI

        api = NumerAPI(public_id=public_id, secret_key=secret_key)
        report = collect_snapshot(api)
    except Exception as error:
        print(json.dumps({"read_only": True, "error": f"{type(error).__name__}: {error}"},
                         ensure_ascii=False, indent=2))
        return 2

    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
