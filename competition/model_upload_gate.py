"""Release gates for activating a hosted Unity v6 Classic model upload."""

from __future__ import annotations

from datetime import datetime, timezone


CUTOVER = datetime(2026, 11, 6, tzinfo=timezone.utc)
EXPECTED_TARGET = "target_jupiter_60"


def _parse_time(value):
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Round timestamps must include a timezone")
    return parsed.astimezone(timezone.utc)


def evaluate_activation_gate(round_record: dict, model_record: dict, upload_id: str,
                             now: datetime | None = None) -> dict:
    """Return blockers for activating one already-uploaded, validated pickle."""
    now = datetime.now(timezone.utc) if now is None else now
    if now.tzinfo is None:
        raise ValueError("Activation checks require a timezone-aware current time")
    now = now.astimezone(timezone.utc)
    blockers = []

    opened = _parse_time(round_record.get("openTime"))
    closed = _parse_time(round_record.get("closeTime"))
    if not opened or not closed or not opened <= now < closed:
        blockers.append("当前没有开放中的 Classic 轮次。")
    if opened and opened < CUTOVER:
        blockers.append("当前轮次在 2026-11-06 Unity v6 切换前开放。")
    if round_record.get("target") != EXPECTED_TARGET:
        blockers.append(f"当前轮次目标不是 {EXPECTED_TARGET}。")

    upload = model_record.get("computePickleUpload") or {}
    if upload.get("id") != upload_id:
        blockers.append("所选 pickle 不属于该模型当前上传记录。")
    if upload.get("validationStatus") != "validated":
        blockers.append("Numerai 尚未将该 pickle 标记为 validated。")
    data_version = str(upload.get("dataVersion") or "")
    if data_version.removeprefix("v") != "6.0":
        blockers.append("上传包未绑定 Unity v6.0 数据版本。")
    runtime_image = str(upload.get("dockerImage", ""))
    runtime_name = str(upload.get("dockerImageName") or upload.get("runtime") or "")
    if "_py_3_13:" not in runtime_image or "(v5)" in runtime_name:
        blockers.append("上传包未绑定受支持的 Python 3.13 Unity 运行时。")
    if model_record.get("submissionWebhook"):
        blockers.append("该模型仍配置了 submission webhook，与 hosted upload 冲突。")

    assigned_slots = upload.get("assignedModelSlots") or []
    already_assigned = model_record.get("id") in assigned_slots or any(
        isinstance(slot, dict) and slot.get("id") == model_record.get("id")
        for slot in assigned_slots
    )
    return {
        "ready": not blockers,
        "already_assigned": already_assigned,
        "blockers": blockers,
        "round_number": round_record.get("number"),
        "round_target": round_record.get("target"),
        "upload_id": upload_id,
        "data_version": data_version,
        "runtime_image": runtime_image or None,
    }
