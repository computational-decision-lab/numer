"""Dry-run or activate a validated Unity v6 Classic model upload."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

if __package__:
    from .model_upload_gate import evaluate_activation_gate
else:
    from model_upload_gate import evaluate_activation_gate


STATUS_QUERY = """query {
  rounds(tournament: 8, limit: 1) {
    number target openTime closeTime closeStakingTime resolveTime
  }
  account {
    models {
      id name tournament submissionWebhook
      computePickleUpload {
        id filename validationStatus triggerStatus
        dataVersion dockerImage dockerImageName runtime assignedModelSlots modelId
      }
    }
  }
}"""
SUBMISSIONS_QUERY = """query($modelId: String) {
  submissions(modelId: $modelId) {
    id filename insertedAt selected tickersAcceptedCount tickersSubmittedCount
    round { number target }
  }
}"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--pickle-id", required=True)
    parser.add_argument("--report", type=Path,
                        help="Optional new JSON report path; existing files are preserved")
    parser.add_argument("--activate", action="store_true",
                        help="Assign the pickle only if every current-round gate passes")
    args = parser.parse_args(argv)
    if args.report and args.report.exists():
        parser.error("report path already exists; use a new path to preserve prior status")
    token = os.environ.get("NUMERAI_MCP_AUTH", "").strip()
    if token.startswith("Token "):
        token = token[6:]
    if "$" not in token:
        parser.error("NUMERAI_MCP_AUTH must contain a Numerai public/secret key pair")
    public_id, secret_key = token.split("$", 1)
    if not public_id or not secret_key:
        parser.error("NUMERAI_MCP_AUTH must contain a Numerai public/secret key pair")

    from numerapi import NumerAPI

    api = NumerAPI(public_id=public_id, secret_key=secret_key, show_progress_bars=False)
    response = api.raw_query(STATUS_QUERY, authorization=True)
    if response.get("errors"):
        raise RuntimeError("Numerai status query returned GraphQL errors")
    data = response["data"]
    rounds = data.get("rounds") or []
    round_record = rounds[0] if rounds else {}
    models = [model for model in data.get("account", {}).get("models", [])
              if model.get("name") == args.model_name and model.get("tournament") == 8]
    if len(models) != 1:
        raise RuntimeError("Expected exactly one account Classic model with that name")
    model = models[0]
    gate = evaluate_activation_gate(round_record, model, args.pickle_id)
    submissions_response = api.raw_query(SUBMISSIONS_QUERY, {"modelId": model["id"]},
                                         authorization=True)
    if submissions_response.get("errors"):
        raise RuntimeError("Numerai submission-status query returned GraphQL errors")
    submissions = submissions_response.get("data", {}).get("submissions") or []
    report = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "activation_requested": args.activate,
        "model_name": args.model_name,
        "round": round_record,
        "upload": model.get("computePickleUpload"),
        "gate": gate,
        "recent_submissions": submissions[-10:],
        "currently_assigned": gate["already_assigned"],
        "activation_performed": False,
    }

    def save_report():
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")

    if not gate["ready"] or gate["already_assigned"] or not args.activate:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        save_report()
        return 2 if not gate["ready"] else 0

    mutation = """mutation($modelId: String!, $pickleId: ID!) {
      assignPickleToModel(modelId: $modelId, pickleId: $pickleId)
    }"""
    assigned = api.raw_query(mutation, {"modelId": model["id"], "pickleId": args.pickle_id},
                             authorization=True)
    if assigned.get("errors") or not assigned.get("data", {}).get("assignPickleToModel"):
        report["activation_error"] = "Numerai did not confirm pickle assignment"
        report["read_only"] = False
        print(json.dumps(report, ensure_ascii=False, indent=2))
        save_report()
        raise RuntimeError(report["activation_error"])
    report["read_only"] = False
    report["currently_assigned"] = True
    report["activation_performed"] = True
    report["assignment_response"] = assigned["data"]["assignPickleToModel"]
    print(json.dumps(report, ensure_ascii=False, indent=2))
    save_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
