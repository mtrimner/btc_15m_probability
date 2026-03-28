"""Laptop-friendly Coinbase BTC-USD 15m candle probability pipeline.

This package contains:
- a websocket recorder that emits compact 1-second state snapshots,
- feature engineering with strict gap handling,
- a calibrated elastic-net logistic model exportable to JSON for Rust,
- a live scorer that can run as a Python sidecar or as a parity-check before a Rust port.
"""

from .constants import CANDLE_SECONDS, DEFAULT_PRODUCT_ID, DEFAULT_WS_URL, FEATURE_VERSION

__all__ = [
    "CANDLE_SECONDS",
    "DEFAULT_PRODUCT_ID",
    "DEFAULT_WS_URL",
    "FEATURE_VERSION",
]
