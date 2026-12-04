"""Read-only API gates for the November 6, 2026 Classic v6 cutover.

Rounds are public. Export NUMERAI_MCP_AUTH to additionally refresh the protected
runtime and hosted dataset version lists; credentials are never written or shown.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path


CUTOVER = datetime(2026, 11, 6, tzinfo=timezone.utc)
EXPECTED_TARGET = "target_jupiter_60"
QUERY = """query {
  rounds(tournament: 8, limit: 1) {
    number target openTime closeTime closeStakingTime resolveTime
    roundScoreConfigs {
      name displayName isPayout defaultMultiplier
      totalScoreDays returnsLagDays dataDelayDays
    }
  }
}"""
AUTHENTICATED_QUERY = QUERY[:-1] + """
  computePickleDockerImages { name image default }
  computePickleDataVersions { name version default experimental }
}"""
RUNTIME_REFERENCE = {
    "retrieved_at_utc": "2026-11-03T16:44:55+00:00",
    "source": "competition_audit.md authenticated read-only snapshot; not a fresh public API result",
    "name": "Python 3.13", "image": "numerai_predict_py_3_13:e782c7d", "default": True,
}


def _timestamp(value):
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("API timestamps must include a timezone")
    return parsed.astimezone(timezone.utc)


def evaluate_release_status(response: dict, now: datetime | None = None) -> dict:
    """Pure release gate evaluation; callers must separately confirm v6 routing."""
    now = datetime.now(timezone.utc) if now is None else now
    if now.tzinfo is None:
        raise ValueError("Release checks require a timezone-aware current time")
    now = now.astimezone(timezone.utc)
    if response.get("errors"):
        raise ValueError("Public API returned GraphQL errors")
    data = response.get("data", response)
    rounds = data.get("rounds") or []
    current = rounds[0] if rounds else {}
    opened, closed = _timestamp(current.get("openTime")), _timestamp(current.get("closeTime"))
    versions = data.get("computePickleDataVersions") or []
    runtimes = data.get("computePickleDockerImages") or []
    payout_scores = [score for score in current.get("roundScoreConfigs", []) if score.get("isPayout")]
    gates = {
        "minimum_date_reached": now >= CUTOVER,
        "new_round_opened_after_cutover": bool(opened and opened >= CUTOVER and opened <= now),
        "submission_window_open": bool(opened and closed and opened <= now < closed),
        "expected_target_confirmed": current.get("target") == EXPECTED_TARGET,
        "payout_configuration_present": bool(payout_scores),
        "v6_upload_version_listed": any(str(version.get("version", "")).removeprefix("v") == "6.0" for version in versions),
        "python313_supported": any("_py_3_13:" in runtime.get("image", "") and "(v5)" not in runtime.get("name", "") for runtime in runtimes),
    }
    explanations = {
        "minimum_date_reached": "尚未到官方公布的 2026-11-06 v6 提交开放日期。",
        "new_round_opened_after_cutover": "尚未观测到 11 月 6 日或之后已实际开放的新轮次。",
        "submission_window_open": "当前轮次不在已开放的预测提交窗口内。",
        "expected_target_confirmed": "当轮目标并非预期 target_jupiter_60；必须核对官方新轮次配置，不能以数据别名替代。",
        "payout_configuration_present": "当轮 API 未提供收益评分配置。",
        "v6_upload_version_listed": "尚未从本次 API 确认 version=6.0；该字段需要认证的只读查询。",
        "python313_supported": "尚未从本次 API 确认非 v5 的 Python 3.13 运行环境；该字段需要认证的只读查询。",
    }
    china_time = timezone(timedelta(hours=8))
    cst_times = {
        name: _timestamp(current.get(name)).astimezone(china_time).isoformat()
        for name in ["openTime", "closeTime", "closeStakingTime", "resolveTime"] if current.get(name)
    }
    return {
        "retrieved_at_utc": now.isoformat(),
        "retrieved_at_cst": now.astimezone(china_time).isoformat(),
        "read_only": True,
        "authenticated": False,
        "minimum_date_utc": CUTOVER.isoformat(),
        "expected_target": EXPECTED_TARGET,
        "current_round": current,
        "current_round_times_cst": cst_times,
        "payout_scores": payout_scores,
        "default_runtime": next((runtime for runtime in runtimes if runtime.get("default")), None),
        "runtime_confirmation": "fresh_api" if "computePickleDockerImages" in data else "requires_authenticated_read_only_query",
        "runtime_reference": RUNTIME_REFERENCE,
        "available_runtimes": runtimes,
        "upload_data_versions": versions,
        "gates": gates,
        "ready_for_release_checks": all(gates.values()),
        "blockers": [explanations[name] for name, passed in gates.items() if not passed],
        "release_note": "这是 API 只读预检查。需确认实际新轮次已接受 v6、显式选择 version=6.0、使用通过 Python 3.13 独立验证的 artifact；结果不表示已上传、提交或押注。",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional local JSON report; otherwise print only")
    args = parser.parse_args(argv)
    from numerapi import NumerAPI

    try:
        # Use only this explicitly provided token, and never emit it. Account,
        # balance, wallet, uploads and all mutation fields are absent from queries.
        token = os.environ.get("NUMERAI_MCP_AUTH", "").strip()
        authorized = bool(token)
        if authorized:
            if token.startswith("Token "):
                token = token[6:]
            if "$" not in token:
                raise ValueError("NUMERAI_MCP_AUTH has an invalid format")
            public_id, secret_key = token.split("$", 1)
            if not public_id or not secret_key:
                raise ValueError("NUMERAI_MCP_AUTH has an invalid format")
            api = NumerAPI(public_id=public_id, secret_key=secret_key)
        else:
            api = NumerAPI()
        response = api.raw_query(AUTHENTICATED_QUERY if authorized else QUERY,
                                 authorization=authorized, retries=1, delay=1)
        status = evaluate_release_status(response)
        status["authenticated"] = authorized
    except Exception as error:
        status = {"read_only": True, "authenticated": False, "ready_for_release_checks": False,
                  "error": type(error).__name__ + ": " + str(error)}
    rendered = json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 2 if "error" in status else 0


if __name__ == "__main__":
    raise SystemExit(main())
