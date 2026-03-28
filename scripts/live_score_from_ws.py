#!/usr/bin/env python3
"""Run the trained model live against Coinbase WS and print one probability per second."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import asyncio
import json
import logging
from collections import deque
from typing import Deque

import pandas as pd

from btc15m_prob.constants import ROLLING_WINDOWS
from btc15m_prob.dataset_core import FEATURE_COLUMNS, build_feature_frame
from btc15m_prob.model_core import ElasticNetLogisticModel
from btc15m_prob.recorder_core import CoinbaseRecorder, RecorderConfig
from btc15m_prob.utils import ensure_dir

DEFAULT_WARMUP_S = 300


class LiveScorer:
    def __init__(
        self,
        model: ElasticNetLogisticModel,
        history_seconds: int = 3_600,
        output_jsonl: Path | None = None,
    ) -> None:
        self.model = model
        self.history: Deque[dict] = deque(maxlen=history_seconds)
        self.output_jsonl = output_jsonl
        self.min_history_rows = max(DEFAULT_WARMUP_S, max(ROLLING_WINDOWS))
        self._handle = None
        if self.output_jsonl is not None:
            ensure_dir(self.output_jsonl.parent)
            self._handle = self.output_jsonl.open("a", encoding="utf-8")

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def on_snapshot(self, row: dict) -> None:
        self.history.append(dict(row))
        if len(self.history) < self.min_history_rows:
            return

        frame = pd.DataFrame(list(self.history))
        features = build_feature_frame(frame, attach_labels=False)
        if features.empty:
            return
        latest = features.iloc[-1]
        ready = int(latest.get("ready_for_scoring", 0)) == 1
        payload = {
            "second_ts": int(latest["second_ts"]),
            "candle_start_ts": int(latest["candle_start_ts"]),
            "time_remaining_s": int(latest["time_remaining_s"]),
            "ready": ready,
        }
        if ready:
            feature_row = {name: float(latest[name]) for name in FEATURE_COLUMNS}
            payload.update(self.model.score_row(feature_row, time_remaining_s=float(latest["time_remaining_s"])))
        line = json.dumps(payload)
        print(line, flush=True)
        if self._handle is not None:
            self._handle.write(line + "\n")
            self._handle.flush()



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="model.json from train_probability_model.py")
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=Path("./runtime_snapshots"),
        help="Where to also persist 1-second snapshots while live scoring.",
    )
    parser.add_argument("--output-jsonl", type=Path, default=None, help="Optional scored output log.")
    parser.add_argument("--product-id", default="BTC-USD")
    parser.add_argument("--ws-url", default="wss://advanced-trade-ws.coinbase.com")
    parser.add_argument("--format", dest="file_format", default="auto", choices=["auto", "parquet", "csv.gz"])
    parser.add_argument("--batch-size", type=int, default=1_000)
    parser.add_argument("--large-trade-size-btc", type=float, default=1.0)
    parser.add_argument(
        "--emit-lag-s",
        type=int,
        default=2,
        help="Delay snapshot and probability emission slightly so exchange-timestamped events are bucketed into the correct second.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


async def async_main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    model = ElasticNetLogisticModel.load_json(args.model)
    scorer = LiveScorer(model=model, output_jsonl=args.output_jsonl)
    ensure_dir(args.record_dir)

    config = RecorderConfig(
        output_dir=args.record_dir,
        product_id=args.product_id,
        ws_url=args.ws_url,
        file_format=args.file_format,
        batch_size=args.batch_size,
        large_trade_size_btc=args.large_trade_size_btc,
        log_level=args.log_level,
        emit_lag_s=args.emit_lag_s,
    )
    recorder = CoinbaseRecorder(config=config, snapshot_handlers=[scorer.on_snapshot])
    try:
        await recorder.run()
    finally:
        scorer.close()


if __name__ == "__main__":
    asyncio.run(async_main())
