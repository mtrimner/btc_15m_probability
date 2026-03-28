"""Model serialization, calibration, and lightweight scoring helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from .constants import FEATURE_VERSION, TIME_REMAINING_BUCKETS
from .utils import ensure_dir, remaining_bucket_key, sigmoid


@dataclass
class IsotonicMap:
    x_thresholds: list[float]
    y_thresholds: list[float]

    def transform(self, values: np.ndarray | Sequence[float]) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        if not self.x_thresholds:
            return np.clip(arr, 0.0, 1.0)
        if len(self.x_thresholds) == 1:
            return np.full_like(arr, fill_value=float(self.y_thresholds[0]), dtype=float)
        return np.interp(
            np.clip(arr, 0.0, 1.0),
            np.asarray(self.x_thresholds, dtype=float),
            np.asarray(self.y_thresholds, dtype=float),
            left=float(self.y_thresholds[0]),
            right=float(self.y_thresholds[-1]),
        )

    @classmethod
    def from_sklearn(cls, model: IsotonicRegression) -> "IsotonicMap":
        return cls(
            x_thresholds=[float(x) for x in model.X_thresholds_],
            y_thresholds=[float(y) for y in model.y_thresholds_],
        )


@dataclass
class BucketedCalibrator:
    bucket_mappings: dict[str, IsotonicMap] = field(default_factory=dict)
    global_mapping: IsotonicMap | None = None
    bucket_defs: list[tuple[int, int]] = field(
        default_factory=lambda: [(int(low), int(high)) for low, high in TIME_REMAINING_BUCKETS]
    )

    def bucket_key_for(self, time_remaining_s: float | int) -> str:
        return remaining_bucket_key(time_remaining_s)

    def has_any_mapping(self) -> bool:
        return self.global_mapping is not None or bool(self.bucket_mappings)

    def transform(self, probabilities: np.ndarray | Sequence[float], time_remaining_s: np.ndarray | Sequence[float]) -> np.ndarray:
        probs = np.asarray(probabilities, dtype=float)
        times = np.asarray(time_remaining_s, dtype=float)
        output = np.clip(probs, 0.0, 1.0).copy()
        if not self.has_any_mapping():
            return output
        for key, mapping in self.bucket_mappings.items():
            low_s, high_s = [int(part) for part in key.split("_")]
            mask = (times >= low_s) & (times < high_s)
            if np.any(mask):
                output[mask] = mapping.transform(output[mask])
        if self.global_mapping is not None:
            unmapped = np.zeros_like(output, dtype=bool)
            for low_s, high_s in self.bucket_defs:
                key = f"{low_s}_{high_s}"
                if key not in self.bucket_mappings:
                    unmapped |= (times >= low_s) & (times < high_s)
            if np.any(unmapped):
                output[unmapped] = self.global_mapping.transform(output[unmapped])
        return np.clip(output, 0.0, 1.0)

    def to_dict(self) -> dict:
        return {
            "bucket_defs": [[low, high] for low, high in self.bucket_defs],
            "bucket_mappings": {
                key: {
                    "x_thresholds": mapping.x_thresholds,
                    "y_thresholds": mapping.y_thresholds,
                }
                for key, mapping in self.bucket_mappings.items()
            },
            "global_mapping": None
            if self.global_mapping is None
            else {
                "x_thresholds": self.global_mapping.x_thresholds,
                "y_thresholds": self.global_mapping.y_thresholds,
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> "BucketedCalibrator":
        bucket_mappings = {
            str(key): IsotonicMap(
                x_thresholds=list(value.get("x_thresholds", [])),
                y_thresholds=list(value.get("y_thresholds", [])),
            )
            for key, value in dict(payload.get("bucket_mappings", {})).items()
        }
        global_payload = payload.get("global_mapping")
        global_mapping = (
            IsotonicMap(
                x_thresholds=list(global_payload.get("x_thresholds", [])),
                y_thresholds=list(global_payload.get("y_thresholds", [])),
            )
            if global_payload
            else None
        )
        bucket_defs = [tuple(map(int, item)) for item in payload.get("bucket_defs", TIME_REMAINING_BUCKETS)]
        return cls(bucket_mappings=bucket_mappings, global_mapping=global_mapping, bucket_defs=bucket_defs)


@dataclass
class ElasticNetLogisticModel:
    feature_names: list[str]
    scaler_mean: list[float]
    scaler_scale: list[float]
    coefficients: list[float]
    intercept: float
    calibrator: BucketedCalibrator | None = None
    feature_version: str = FEATURE_VERSION

    def raw_probability(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        mean = np.asarray(self.scaler_mean, dtype=float)
        scale = np.asarray(self.scaler_scale, dtype=float)
        coef = np.asarray(self.coefficients, dtype=float)
        z = ((x - mean) / np.where(scale == 0.0, 1.0, scale)) @ coef + float(self.intercept)
        return sigmoid(z)

    def probability(self, features: np.ndarray, time_remaining_s: np.ndarray | Sequence[float]) -> np.ndarray:
        raw = self.raw_probability(features)
        if self.calibrator is None:
            return np.clip(raw, 0.0, 1.0)
        return self.calibrator.transform(raw, time_remaining_s)

    def score_row(self, feature_row: Mapping[str, float], time_remaining_s: float | int) -> dict[str, float]:
        vector = np.asarray([[float(feature_row[name]) for name in self.feature_names]], dtype=float)
        raw = float(self.raw_probability(vector)[0])
        calibrated = float(self.probability(vector, np.asarray([time_remaining_s]))[0])
        return {
            "prob_green_raw": raw,
            "prob_green": calibrated,
            "prob_red": 1.0 - calibrated,
        }

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "model_type": "elastic_net_logistic",
            "feature_version": self.feature_version,
            "feature_names": self.feature_names,
            "scaler_mean": self.scaler_mean,
            "scaler_scale": self.scaler_scale,
            "coefficients": self.coefficients,
            "intercept": self.intercept,
            "calibration": None if self.calibrator is None else self.calibrator.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> "ElasticNetLogisticModel":
        calibrator_payload = payload.get("calibration")
        calibrator = BucketedCalibrator.from_dict(calibrator_payload) if calibrator_payload else None
        return cls(
            feature_names=list(payload["feature_names"]),
            scaler_mean=[float(x) for x in payload["scaler_mean"]],
            scaler_scale=[float(x) for x in payload["scaler_scale"]],
            coefficients=[float(x) for x in payload["coefficients"]],
            intercept=float(payload["intercept"]),
            calibrator=calibrator,
            feature_version=str(payload.get("feature_version", FEATURE_VERSION)),
        )

    def save_json(self, output_path: str | Path, *, metadata: Mapping | None = None) -> Path:
        path = Path(output_path)
        ensure_dir(path.parent)
        payload = self.to_dict()
        if metadata:
            payload["metadata"] = dict(metadata)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        return path

    @classmethod
    def load_json(cls, path: str | Path) -> "ElasticNetLogisticModel":
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)



def fit_bucketed_isotonic(
    probabilities: Sequence[float],
    targets: Sequence[float],
    time_remaining_s: Sequence[float],
    *,
    min_bucket_samples: int = 200,
) -> BucketedCalibrator:
    probs = np.asarray(probabilities, dtype=float)
    y = np.asarray(targets, dtype=float)
    times = np.asarray(time_remaining_s, dtype=float)

    calibrator = BucketedCalibrator()
    if len(probs) == 0:
        return calibrator

    if len(np.unique(y)) < 2:
        return calibrator

    global_iso = IsotonicRegression(out_of_bounds="clip")
    global_iso.fit(probs, y)
    calibrator.global_mapping = IsotonicMap.from_sklearn(global_iso)

    for low_s, high_s in TIME_REMAINING_BUCKETS:
        mask = (times >= low_s) & (times < high_s)
        if mask.sum() < min_bucket_samples:
            continue
        unique_targets = np.unique(y[mask])
        if len(unique_targets) < 2:
            continue
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(probs[mask], y[mask])
        calibrator.bucket_mappings[f"{low_s}_{high_s}"] = IsotonicMap.from_sklearn(iso)
    return calibrator


def classification_metrics(y_true: Sequence[float], y_prob: Sequence[float]) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-8, 1.0 - 1e-8)
    output = {
        "log_loss": float(log_loss(y, p, labels=[0.0, 1.0])),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
    }
    if len(np.unique(y)) < 2:
        output["auc"] = float("nan")
    else:
        try:
            output["auc"] = float(roc_auc_score(y, p))
        except ValueError:
            output["auc"] = float("nan")
    return output
