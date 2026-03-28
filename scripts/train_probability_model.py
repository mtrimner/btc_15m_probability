#!/usr/bin/env python3
"""Train a calibrated elastic-net logistic model for 15m candle green/red probability."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from btc15m_prob.dataset_core import FEATURE_COLUMNS
from btc15m_prob.model_core import (
    ElasticNetLogisticModel,
    classification_metrics,
    fit_bucketed_isotonic,
)


def load_dataset(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.name.endswith(".csv.gz"):
        return pd.read_csv(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError("Dataset must be .parquet, .csv.gz, or .csv")


def choose_split_sizes(n_candles: int, requested_cal: int | None, requested_test: int | None) -> tuple[int, int, int]:
    if n_candles < 10:
        raise ValueError(
            f"Need at least 10 complete candles to smoke-test training. Only found {n_candles}."
        )
    cal_n = requested_cal if requested_cal is not None else max(2, int(round(n_candles * 0.2)))
    test_n = requested_test if requested_test is not None else max(2, int(round(n_candles * 0.2)))
    while n_candles - cal_n - test_n < max(4, int(round(n_candles * 0.4))):
        if cal_n > 2:
            cal_n -= 1
        elif test_n > 2:
            test_n -= 1
        else:
            break
    train_n = n_candles - cal_n - test_n
    if train_n < 4:
        raise ValueError(
            f"Not enough candles after split: train={train_n}, cal={cal_n}, test={test_n}."
        )
    return train_n, cal_n, test_n


def build_masks(df: pd.DataFrame, train_n: int, cal_n: int, test_n: int) -> dict[str, pd.Series]:
    unique_candles = np.sort(df["candle_start_ts"].unique())
    train_candles = set(unique_candles[:train_n])
    cal_candles = set(unique_candles[train_n : train_n + cal_n])
    test_candles = set(unique_candles[train_n + cal_n : train_n + cal_n + test_n])
    return {
        "train": df["candle_start_ts"].isin(train_candles),
        "cal": df["candle_start_ts"].isin(cal_candles),
        "test": df["candle_start_ts"].isin(test_candles),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Dataset from build_training_dataset.py")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--c", type=float, default=0.5, help="Inverse regularization strength.")
    parser.add_argument("--l1-ratio", type=float, default=0.15)
    parser.add_argument("--max-iter", type=int, default=4_000)
    parser.add_argument("--cal-candles", type=int, default=None)
    parser.add_argument("--test-candles", type=int, default=None)
    parser.add_argument("--min-bucket-samples", type=int, default=200)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.dataset)
    dataset = dataset[dataset["is_trainable"] == True].copy()
    if dataset.empty:
        raise SystemExit("No trainable rows found. Build the dataset first and check gap handling.")

    unique_candles = np.sort(dataset["candle_start_ts"].unique())
    train_n, cal_n, test_n = choose_split_sizes(
        len(unique_candles), requested_cal=args.cal_candles, requested_test=args.test_candles
    )
    masks = build_masks(dataset, train_n=train_n, cal_n=cal_n, test_n=test_n)

    x_train = dataset.loc[masks["train"], FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = dataset.loc[masks["train"], "target_green"].to_numpy(dtype=float)
    w_train = dataset.loc[masks["train"], "sample_weight"].to_numpy(dtype=float)

    x_cal = dataset.loc[masks["cal"], FEATURE_COLUMNS].to_numpy(dtype=float)
    y_cal = dataset.loc[masks["cal"], "target_green"].to_numpy(dtype=float)
    t_cal = dataset.loc[masks["cal"], "time_remaining_s"].to_numpy(dtype=float)

    x_test = dataset.loc[masks["test"], FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = dataset.loc[masks["test"], "target_green"].to_numpy(dtype=float)
    t_test = dataset.loc[masks["test"], "time_remaining_s"].to_numpy(dtype=float)

    if len(np.unique(y_train)) < 2:
        raise SystemExit(
            "Training split contains only one class. Record more data or reduce the train/cal/test split sizes."
        )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_cal_scaled = scaler.transform(x_cal)
    x_test_scaled = scaler.transform(x_test)

    model = LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        C=args.c,
        l1_ratio=args.l1_ratio,
        max_iter=args.max_iter,
        fit_intercept=True,
        random_state=7,
    )
    model.fit(x_train_scaled, y_train, sample_weight=w_train)

    p_train_raw = model.predict_proba(x_train_scaled)[:, 1]
    p_cal_raw = model.predict_proba(x_cal_scaled)[:, 1]
    p_test_raw = model.predict_proba(x_test_scaled)[:, 1]

    calibrator = fit_bucketed_isotonic(
        probabilities=p_cal_raw,
        targets=y_cal,
        time_remaining_s=t_cal,
        min_bucket_samples=args.min_bucket_samples,
    )
    calibration_skipped_reason = None
    if len(p_cal_raw) == 0:
        calibration_skipped_reason = "empty_calibration_split"
    elif len(np.unique(y_cal)) < 2:
        calibration_skipped_reason = "single_class_calibration_split"
    calibration_info = {
        "calibration_used": calibrator.has_any_mapping(),
        "calibration_global_used": calibrator.global_mapping is not None,
        "calibration_bucket_count": int(len(calibrator.bucket_mappings)),
        "calibration_skipped_reason": calibration_skipped_reason,
    }

    model_json = ElasticNetLogisticModel(
        feature_names=FEATURE_COLUMNS,
        scaler_mean=[float(v) for v in scaler.mean_],
        scaler_scale=[float(v) for v in scaler.scale_],
        coefficients=[float(v) for v in model.coef_[0]],
        intercept=float(model.intercept_[0]),
        calibrator=calibrator,
    )

    p_train = calibrator.transform(
        p_train_raw, dataset.loc[masks["train"], "time_remaining_s"].to_numpy(dtype=float)
    )
    p_cal = calibrator.transform(p_cal_raw, t_cal)
    p_test = calibrator.transform(p_test_raw, t_test)

    metrics = {
        "calibration": calibration_info,
        "raw": {
            "train": classification_metrics(y_train, p_train_raw),
            "cal": classification_metrics(y_cal, p_cal_raw),
            "test": classification_metrics(y_test, p_test_raw),
        },
        "calibrated": {
            "train": classification_metrics(y_train, p_train),
            "cal": classification_metrics(y_cal, p_cal),
            "test": classification_metrics(y_test, p_test),
        },
        "split": {
            "train_candles": int(train_n),
            "cal_candles": int(cal_n),
            "test_candles": int(test_n),
            "train_rows": int(masks["train"].sum()),
            "cal_rows": int(masks["cal"].sum()),
            "test_rows": int(masks["test"].sum()),
        },
    }

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(args.dataset),
        "rows_total": int(len(dataset)),
        "candles_total": int(len(unique_candles)),
        "label_definition": "1 if final 15m candle close > open, 0 if final close < open, doji dropped",
        "feature_count": len(FEATURE_COLUMNS),
        "train_candle_start": int(unique_candles[0]),
        "train_candle_end": int(unique_candles[train_n - 1]),
        "cal_candle_start": int(unique_candles[train_n]),
        "cal_candle_end": int(unique_candles[train_n + cal_n - 1]),
        "test_candle_start": int(unique_candles[train_n + cal_n]),
        "test_candle_end": int(unique_candles[train_n + cal_n + test_n - 1]),
        "hyperparameters": {
            "C": args.c,
            "l1_ratio": args.l1_ratio,
            "max_iter": args.max_iter,
        },
        **calibration_info,
    }

    model_path = model_json.save_json(args.output_dir / "model.json", metadata=metadata)
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")

    coef_frame = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "coefficient": model.coef_[0],
            "abs_coefficient": np.abs(model.coef_[0]),
        }
    ).sort_values("abs_coefficient", ascending=False)
    coef_frame.to_csv(args.output_dir / "coefficients.csv", index=False)

    summary = {
        "model_path": str(model_path),
        "test_log_loss_calibrated": metrics["calibrated"]["test"]["log_loss"],
        "test_brier_calibrated": metrics["calibrated"]["test"]["brier"],
        "test_accuracy_calibrated": metrics["calibrated"]["test"]["accuracy"],
        "calibration_used": calibration_info["calibration_used"],
        "train_candles": train_n,
        "cal_candles": cal_n,
        "test_candles": test_n,
    }
    print(json.dumps(summary, indent=2))
