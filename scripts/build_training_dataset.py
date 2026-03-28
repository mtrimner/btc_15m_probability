#!/usr/bin/env python3
"""Convert raw 1-second snapshot files into a trainable labeled dataset."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json

from btc15m_prob.dataset_core import build_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path", type=Path, help="Snapshot directory or a single snapshot file.")
    parser.add_argument("output_dataset", type=Path, help="Output dataset path (.parquet or .csv.gz).")
    parser.add_argument("--metadata-output", type=Path, default=None)
    parser.add_argument("--warmup-s", type=int, default=300)
    parser.add_argument("--max-heartbeat-lag-s", type=int, default=2)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = build_dataset(
        input_path=args.input_path,
        output_dataset_path=args.output_dataset,
        metadata_output_path=args.metadata_output,
        warmup_s=args.warmup_s,
        max_heartbeat_lag_s=args.max_heartbeat_lag_s,
    )
    print(json.dumps(result.summary, indent=2))
