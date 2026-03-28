#!/usr/bin/env python3
"""Record compact 1-second BTC-USD state snapshots from Coinbase Advanced Trade WS."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import asyncio
import logging

from btc15m_prob.recorder_core import CoinbaseRecorder, RecorderConfig
from btc15m_prob.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for snapshot files.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Optional directory for raw jsonl.gz logs.")
    parser.add_argument("--product-id", default="BTC-USD")
    parser.add_argument("--ws-url", default="wss://advanced-trade-ws.coinbase.com")
    parser.add_argument(
        "--format",
        dest="file_format",
        default="auto",
        choices=["auto", "parquet", "csv.gz"],
        help="Preferred snapshot storage format.",
    )
    parser.add_argument("--batch-size", type=int, default=1_000)
    parser.add_argument("--large-trade-size-btc", type=float, default=1.0)
    parser.add_argument(
        "--emit-lag-s",
        type=int,
        default=2,
        help="Delay snapshot emission by a small amount so exchange-timestamped events land in the correct second.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


async def async_main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    ensure_dir(args.output_dir)
    if args.raw_dir is not None:
        ensure_dir(args.raw_dir)

    config = RecorderConfig(
        output_dir=args.output_dir,
        raw_dir=args.raw_dir,
        product_id=args.product_id,
        ws_url=args.ws_url,
        file_format=args.file_format,
        batch_size=args.batch_size,
        large_trade_size_btc=args.large_trade_size_btc,
        log_level=args.log_level,
        emit_lag_s=args.emit_lag_s,
    )
    recorder = CoinbaseRecorder(config=config)
    await recorder.run()


if __name__ == "__main__":
    asyncio.run(async_main())
