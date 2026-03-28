import unittest

import pandas as pd

from btc15m_prob.constants import CANDLE_SECONDS
from btc15m_prob.dataset_core import build_feature_frame


def make_row(session_id: str, session_start_ts_s: int, second_ts: int, price: float, *, trade_count: int = 1) -> dict:
    row = {
        "session_id": session_id,
        "session_start_ts_s": session_start_ts_s,
        "reconnect_index": 0,
        "product_id": "BTC-USD",
        "second_ts": second_ts,
        "book_in_sync": True,
        "heartbeat_counter": second_ts,
        "heartbeat_gap": False,
        "seconds_since_last_heartbeat": 0,
        "seconds_since_last_trade": 0 if trade_count else second_ts - session_start_ts_s,
        "last_trade_price": price if trade_count else None,
        "first_trade_px": price if trade_count else None,
        "last_trade_px": price if trade_count else None,
        "max_trade_px": price if trade_count else None,
        "min_trade_px": price if trade_count else None,
        "trade_count": trade_count,
        "trade_volume": float(trade_count),
        "trade_notional": price * float(trade_count) if trade_count else 0.0,
        "aggressor_buy_volume": float(trade_count),
        "aggressor_sell_volume": 0.0,
        "aggressor_signed_volume": float(trade_count),
        "aggressor_buy_count": trade_count,
        "aggressor_sell_count": 0,
        "large_trade_count": 0,
        "bid_update_count": 1,
        "ask_update_count": 1,
        "bid_add_size": 1.0,
        "bid_cancel_size": 0.0,
        "ask_add_size": 1.0,
        "ask_cancel_size": 0.0,
        "best_bid_px": price - 0.5,
        "best_bid_sz": 2.0,
        "best_ask_px": price + 0.5,
        "best_ask_sz": 2.5,
        "mid_price": price,
        "spread": 1.0,
        "microprice_l1": price + 0.05,
        "vamp_5": price + 0.02,
        "bid_depth_1": 2.0,
        "ask_depth_1": 2.5,
        "bid_depth_3": 6.0,
        "ask_depth_3": 7.5,
        "bid_depth_5": 10.0,
        "ask_depth_5": 12.5,
    }
    for level in range(1, 6):
        row[f"bid_px_{level}"] = price - 0.5 - (level - 1) * 0.5
        row[f"bid_sz_{level}"] = 2.0 + level
        row[f"ask_px_{level}"] = price + 0.5 + (level - 1) * 0.5
        row[f"ask_sz_{level}"] = 2.5 + level
    return row


class BuildFeatureFrameTests(unittest.TestCase):
    def test_candle_open_not_known_until_first_trade_occurs(self) -> None:
        base = 1_700_000_000
        candle_start = base - (base % CANDLE_SECONDS)
        rows = []
        for idx in range(400):
            trade_count = 0 if idx < 2 else 1
            rows.append(
                make_row(
                    "trade_delay",
                    candle_start,
                    candle_start + idx,
                    30_500.0 + idx * 0.1,
                    trade_count=trade_count,
                )
            )

        features = build_feature_frame(pd.DataFrame(rows), attach_labels=False)

        row0 = features.iloc[0]
        row1 = features.iloc[1]
        row2 = features.iloc[2]
        self.assertEqual(int(row0["candle_open_known"]), 0)
        self.assertEqual(int(row0["ready_for_scoring"]), 0)
        self.assertEqual(int(row1["candle_open_known"]), 0)
        self.assertEqual(int(row1["ready_for_scoring"]), 0)
        self.assertEqual(int(row2["candle_open_known"]), 1)

    def test_partial_candle_uses_absolute_time_and_not_ready_for_scoring(self) -> None:
        base = 1_700_000_000
        candle_start = base - (base % CANDLE_SECONDS)
        observed_start = candle_start + 300
        rows = [
            make_row("partial", observed_start, observed_start + idx, 30_000.0 + idx * 0.1)
            for idx in range(400)
        ]

        features = build_feature_frame(pd.DataFrame(rows), attach_labels=False)

        first = features.iloc[0]
        last = features.iloc[-1]
        self.assertEqual(int(first["candle_elapsed_s"]), 301)
        self.assertEqual(int(first["time_remaining_s"]), 599)
        self.assertFalse(bool(first["candle_open_known"]))
        self.assertEqual(int(last["model_ready"]), 1)
        self.assertEqual(int(last["ready_for_scoring"]), 0)

    def test_incomplete_previous_candle_does_not_leak_context(self) -> None:
        base = 1_700_000_000
        candle_start = base - (base % CANDLE_SECONDS)
        rows: list[dict] = []

        for idx in range(300):
            ts = candle_start + 600 + idx
            rows.append(make_row("context", candle_start + 600, ts, 31_000.0 + idx * 0.2))
        for idx in range(CANDLE_SECONDS):
            ts = candle_start + CANDLE_SECONDS + idx
            rows.append(make_row("context", candle_start + 600, ts, 32_000.0 + idx * 0.05))

        features = build_feature_frame(pd.DataFrame(rows), attach_labels=True)
        second_candle = features[features["candle_start_ts"] == candle_start + CANDLE_SECONDS]
        first_row = second_candle.iloc[0]

        self.assertEqual(int(first_row["prev_candle_available"]), 0)
        self.assertEqual(float(first_row["prev_candle_return_1"]), 0.0)
        self.assertEqual(float(first_row["prev_candle_range_1"]), 0.0)
        self.assertEqual(float(first_row["prev_candle_volume_1"]), 0.0)
        self.assertEqual(float(first_row["prev3_candle_return_mean"]), 0.0)
        self.assertEqual(float(first_row["prev3_candle_range_mean"]), 0.0)
        self.assertEqual(float(first_row["prev3_candle_volume_mean"]), 0.0)


if __name__ == "__main__":
    unittest.main()
