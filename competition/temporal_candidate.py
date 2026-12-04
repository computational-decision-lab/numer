"""Parsing for the finite, pre-registered temporal shadow candidates."""
from __future__ import annotations


ALLOWED_HORIZONS = (4, 13, 26, 52, 104)


def candidate_horizons(candidate: str) -> tuple[int, ...]:
    """Parse ``hist_rank_<h>w[_plus_<h>w>...]`` from the registered grid."""
    prefix = "hist_rank_"
    if not candidate.startswith(prefix):
        raise ValueError(f"unsupported shadow candidate: {candidate!r}")
    parts = candidate[len(prefix):].split("_plus_")
    if not parts or any(not part.endswith("w") for part in parts):
        raise ValueError(f"invalid shadow candidate horizon syntax: {candidate!r}")
    try:
        horizons = tuple(int(part[:-1]) for part in parts)
    except ValueError as exc:
        raise ValueError(f"invalid shadow candidate horizon syntax: {candidate!r}") from exc
    if any(horizon not in ALLOWED_HORIZONS for horizon in horizons):
        raise ValueError(f"shadow candidate contains an unregistered horizon: {candidate!r}")
    if tuple(sorted(set(horizons))) != horizons:
        raise ValueError(f"shadow candidate horizons must be unique and sorted: {candidate!r}")
    return horizons
