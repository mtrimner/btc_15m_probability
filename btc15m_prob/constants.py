"""Project constants used across recorder, feature engineering, and training."""

from __future__ import annotations

DEFAULT_WS_URL = "wss://advanced-trade-ws.coinbase.com"
DEFAULT_PRODUCT_ID = "BTC-USD"
CANDLE_SECONDS = 15 * 60
DEPTH_LEVELS = 5
ROLLING_WINDOWS = (5, 15, 60, 300)
FEATURE_VERSION = "v1"

# Remaining-time calibration buckets in seconds.
# Buckets are [low, high), except the last bucket which is inclusive on the upper end in code.
TIME_REMAINING_BUCKETS = (
    (0, 60),
    (60, 300),
    (300, 600),
    (600, 901),
)

# Threshold for marking a trade as large. This is configurable at runtime too.
DEFAULT_LARGE_TRADE_SIZE_BTC = 1.0

# Columns that should be present in 1-second snapshot files.
SNAPSHOT_CORE_COLUMNS = [
    "session_id",
    "session_start_ts_s",
    "reconnect_index",
    "product_id",
    "second_ts",
    "book_in_sync",
    "heartbeat_counter",
    "heartbeat_gap",
    "seconds_since_last_heartbeat",
    "seconds_since_last_trade",
    "last_trade_price",
    "first_trade_px",
    "last_trade_px",
    "max_trade_px",
    "min_trade_px",
    "trade_count",
    "trade_volume",
    "trade_notional",
    "aggressor_buy_volume",
    "aggressor_sell_volume",
    "aggressor_signed_volume",
    "aggressor_buy_count",
    "aggressor_sell_count",
    "large_trade_count",
    "bid_update_count",
    "ask_update_count",
    "bid_add_size",
    "bid_cancel_size",
    "ask_add_size",
    "ask_cancel_size",
    "best_bid_px",
    "best_bid_sz",
    "best_ask_px",
    "best_ask_sz",
    "mid_price",
    "spread",
    "microprice_l1",
    "vamp_5",
    "bid_depth_1",
    "ask_depth_1",
    "bid_depth_3",
    "ask_depth_3",
    "bid_depth_5",
    "ask_depth_5",
]

for level in range(1, DEPTH_LEVELS + 1):
    SNAPSHOT_CORE_COLUMNS.extend(
        [
            f"bid_px_{level}",
            f"bid_sz_{level}",
            f"ask_px_{level}",
            f"ask_sz_{level}",
        ]
    )
