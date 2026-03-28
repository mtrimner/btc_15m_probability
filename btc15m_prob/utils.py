"""Utility helpers."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .constants import CANDLE_SECONDS, TIME_REMAINING_BUCKETS


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat()


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def parse_coinbase_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    return datetime.fromisoformat(normalized)


def ts_to_epoch_s(value: datetime | None) -> int | None:
    if value is None:
        return None
    return int(value.timestamp())


def floor_to_candle_start(epoch_s: int, candle_seconds: int = CANDLE_SECONDS) -> int:
    return epoch_s - (epoch_s % candle_seconds)


def safe_div(numerator: float | int, denominator: float | int, default: float = 0.0) -> float:
    if denominator in (0, 0.0) or denominator is None:
        return default
    return float(numerator) / float(denominator)


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def remaining_bucket_key(time_remaining_s: float | int) -> str:
    value = int(time_remaining_s)
    for low, high in TIME_REMAINING_BUCKETS:
        if low <= value < high:
            return f"{low}_{high}"
    low, high = TIME_REMAINING_BUCKETS[-1]
    return f"{low}_{high}"


def hour_day_cyclical_features(epoch_s: Iterable[int]) -> dict[str, np.ndarray]:
    values = np.array(list(epoch_s), dtype=np.int64)
    dt = values % 86_400
    hour_angle = 2.0 * math.pi * (dt / 86_400.0)
    dow = ((values // 86_400) + 4) % 7  # 1970-01-01 was a Thursday.
    dow_angle = 2.0 * math.pi * (dow / 7.0)
    return {
        "hour_utc_sin": np.sin(hour_angle),
        "hour_utc_cos": np.cos(hour_angle),
        "dow_sin": np.sin(dow_angle),
        "dow_cos": np.cos(dow_angle),
    }


def json_default(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)!r} is not JSON serializable")


def write_json(path: str | Path, payload: Any, indent: int = 2) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=indent, default=json_default)
        handle.write("\n")
