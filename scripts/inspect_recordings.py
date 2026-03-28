#!/usr/bin/env python3
"""Summarize recording health before spending weeks collecting data."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json

from btc15m_prob.dataset_core import summarize_snapshots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path", type=Path, help="Snapshot directory or file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = summarize_snapshots(args.input_path)
    print(json.dumps(summary, indent=2))
