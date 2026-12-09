"""Hard $5.00 USD Modal L4 GPU budget ledger and pre-launch spend guard."""

from __future__ import annotations

import json
import math
import os
import uuid
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any

L4_USD_PER_SECOND = 0.000206
DEFAULT_CAP_USD = 5.0


class BudgetExceededError(RuntimeError):
    """Raised when projected Modal GPU spend would exceed the configured USD cap."""


def _validate_real(value: Any, name: str, *, allow_zero: bool = True) -> float:
    """Validate that `value` is a finite real number (excluding bool) within bounds."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if out < 0.0:
            raise ValueError(f"{name} must be non-negative, got {out}")
    elif out <= 0.0:
        raise ValueError(f"{name} must be positive, got {out}")
    return out


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write canonical UTF-8 JSON rejecting NaN/Inf."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    raw = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    tmp_path.write_bytes(raw)
    os.replace(tmp_path, target)


def load_ledger(ledger_path: Path, *, cap_usd: float = DEFAULT_CAP_USD) -> dict[str, Any]:
    """Load and validate a budget ledger JSON file, or initialize an empty ledger."""
    cap = _validate_real(cap_usd, "cap_usd", allow_zero=False)
    path = Path(ledger_path)
    if not path.exists():
        return {
            "schema_version": "1.0",
            "cap_usd": cap,
            "rate_usd_per_s": L4_USD_PER_SECOND,
            "total_gpu_seconds": 0.0,
            "total_usd": 0.0,
            "remaining_usd": cap,
            "entries": [],
        }

    data = json.loads(path.read_bytes().decode("utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError(f"Invalid budget ledger schema in {path}")

    entries = list(data["entries"])
    total_gpu_s = 0.0
    total_usd = 0.0
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid ledger entry at index {idx}")
        gpu_s = _validate_real(entry.get("gpu_seconds"), f"entries[{idx}].gpu_seconds")
        cost = _validate_real(entry.get("cost_usd"), f"entries[{idx}].cost_usd")
        total_gpu_s += gpu_s
        total_usd += cost

    return {
        "schema_version": str(data.get("schema_version", "1.0")),
        "cap_usd": cap,
        "rate_usd_per_s": float(data.get("rate_usd_per_s", L4_USD_PER_SECOND)),
        "total_gpu_seconds": float(total_gpu_s),
        "total_usd": float(total_usd),
        "remaining_usd": float(cap - total_usd),
        "entries": entries,
    }


def check_can_spend(
    ledger_path: Path,
    projected_usd: float,
    *,
    cap_usd: float = DEFAULT_CAP_USD,
) -> dict[str, Any]:
    """Verify `total_usd + projected_usd <= cap_usd`; raise BudgetExceededError otherwise."""
    proj = _validate_real(projected_usd, "projected_usd")
    cap = _validate_real(cap_usd, "cap_usd", allow_zero=False)
    ledger = load_ledger(ledger_path, cap_usd=cap)
    projected_total = ledger["total_usd"] + proj
    if projected_total > cap:
        raise BudgetExceededError(
            f"Projected spend ${projected_total:.4f} (spent ${ledger['total_usd']:.4f} + "
            f"projected ${proj:.4f}) exceeds cap ${cap:.2f}"
        )
    return {
        **ledger,
        "projected_usd": proj,
        "projected_total_usd": float(projected_total),
        "allowed": True,
    }


def record_spend(
    ledger_path: Path,
    step_id: str,
    gpu_seconds: float,
    *,
    rate_usd_per_s: float = L4_USD_PER_SECOND,
    metadata: dict[str, Any] | None = None,
    cap_usd: float = DEFAULT_CAP_USD,
) -> dict[str, Any]:
    """Persist metered GPU spend for `step_id` atomically and return updated ledger."""
    if not isinstance(step_id, str) or not step_id.strip():
        raise ValueError(f"step_id must be a non-empty string, got {step_id!r}")
    gpu_s = _validate_real(gpu_seconds, "gpu_seconds")
    rate = _validate_real(rate_usd_per_s, "rate_usd_per_s", allow_zero=False)
    cap = _validate_real(cap_usd, "cap_usd", allow_zero=False)
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("metadata must be a dict or None")

    ledger = load_ledger(ledger_path, cap_usd=cap)
    cost_usd = float(gpu_s * rate)
    entry = {
        "step_id": step_id,
        "gpu_seconds": gpu_s,
        "rate_usd_per_s": rate,
        "cost_usd": cost_usd,
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metadata": dict(metadata) if metadata is not None else {},
    }
    entries = [*ledger["entries"], entry]
    total_gpu_s = float(ledger["total_gpu_seconds"] + gpu_s)
    total_usd = float(ledger["total_usd"] + cost_usd)
    updated = {
        "schema_version": "1.0",
        "cap_usd": cap,
        "rate_usd_per_s": rate,
        "total_gpu_seconds": total_gpu_s,
        "total_usd": total_usd,
        "remaining_usd": float(cap - total_usd),
        "entries": entries,
    }
    _atomic_write_json(Path(ledger_path), updated)
    return updated
