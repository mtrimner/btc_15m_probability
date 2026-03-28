"""Feature engineering and dataset building for the BTC-USD 15m candle model."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .constants import CANDLE_SECONDS, FEATURE_VERSION, ROLLING_WINDOWS
from .storage import discover_snapshot_files, read_snapshot_directory, save_dataframe
from .utils import hour_day_cyclical_features, write_json

LOGGER = logging.getLogger(__name__)
EPS = 1e-12


FEATURE_COLUMNS: list[str] = [
    "time_remaining_frac",
    "candle_elapsed_frac",
    "log_mid_over_open",
    "log_ref_over_open",
    "ref_vs_vwap_bps",
    "drawdown_from_high_bps",
    "bounce_from_low_bps",
    "cum_volume_candle",
    "cum_signed_volume_imbalance_candle",
    "cum_trade_count_candle",
    "candle_realized_vol_so_far",
    "z_open_remaining_300",
    "spread_bps",
    "l1_imbalance",
    "depth_3_imbalance",
    "depth_5_imbalance",
    "micro_delta_bps",
    "vamp_delta_bps",
    "best_size_log_ratio",
    "bid_gap_12_bps",
    "ask_gap_12_bps",
    "bid_gap_23_bps",
    "ask_gap_23_bps",
    "prev_candle_available",
    "prev_candle_return_1",
    "prev_candle_range_1",
    "prev_candle_volume_1",
    "prev3_candle_return_mean",
    "prev3_candle_range_mean",
    "prev3_candle_volume_mean",
    "hour_utc_sin",
    "hour_utc_cos",
    "dow_sin",
    "dow_cos",
]

for window in ROLLING_WINDOWS:
    FEATURE_COLUMNS.extend(
        [
            f"ret_{window}s",
            f"rv_{window}s",
            f"trade_volume_{window}s",
            f"signed_volume_imbalance_{window}s",
            f"trade_count_{window}s",
            f"large_trade_count_{window}s",
            f"ofi_l1_{window}s",
            f"depth_ofi_5_{window}s",
            f"book_update_count_{window}s",
            f"add_cancel_imbalance_{window}s",
        ]
    )


@dataclass
class DatasetBuildResult:
    frame: pd.DataFrame
    summary: dict


def _ensure_numeric(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")


def _first_valid(series: pd.Series) -> float:
    values = series.dropna()
    return float(values.iloc[0]) if not values.empty else math.nan


def _last_valid(series: pd.Series) -> float:
    values = series.dropna()
    return float(values.iloc[-1]) if not values.empty else math.nan


def _group_rolling_sum(df: pd.DataFrame, group_col: str, value_col: str, window: int) -> pd.Series:
    return df.groupby(group_col)[value_col].transform(
        lambda series: series.rolling(window=window, min_periods=window).sum()
    )


def _group_rolling_std(df: pd.DataFrame, group_col: str, value_col: str, window: int) -> pd.Series:
    return df.groupby(group_col)[value_col].transform(
        lambda series: series.rolling(window=window, min_periods=window).std(ddof=0)
    )


def _rolling_mean_by_block(series: pd.Series, block_ids: pd.Series, window: int) -> pd.Series:
    return series.groupby(block_ids).transform(
        lambda values: values.rolling(window=window, min_periods=1).mean()
    )


def _actual_trade_mask(group: pd.DataFrame) -> pd.Series:
    return (
        group["trade_count"].fillna(0).gt(0)
        & group["first_trade_px"].notna()
        & np.isfinite(group["first_trade_px"])
    )


def _first_actual_trade_second(group: pd.DataFrame) -> float:
    actual_trades = group.loc[_actual_trade_mask(group), "second_in_candle"]
    return float(actual_trades.iloc[0]) if not actual_trades.empty else math.nan


def _observed_candle_open(group: pd.DataFrame) -> float:
    actual_trades = group.loc[_actual_trade_mask(group), "first_trade_px"]
    return float(actual_trades.iloc[0]) if not actual_trades.empty else math.nan


def build_feature_frame(
    snapshot_df: pd.DataFrame,
    *,
    warmup_s: int = 300,
    max_heartbeat_lag_s: int = 2,
    attach_labels: bool = True,
) -> pd.DataFrame:
    """Create a feature frame from one-second snapshots.

    The function is deliberately strict about gaps:
    - any session change or missing second starts a new segment,
    - any row marked with a heartbeat gap starts a new segment,
    - candles that do not have all 900 seconds in one segment are marked invalid and dropped from training.
    """

    if snapshot_df.empty:
        return snapshot_df.copy()

    df = snapshot_df.copy()
    numeric_columns = [
        "session_start_ts_s",
        "reconnect_index",
        "second_ts",
        "heartbeat_counter",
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
    for level in range(1, 6):
        numeric_columns.extend(
            [f"bid_px_{level}", f"bid_sz_{level}", f"ask_px_{level}", f"ask_sz_{level}"]
        )
    _ensure_numeric(df, numeric_columns)

    for bool_col in ["book_in_sync", "heartbeat_gap"]:
        if bool_col in df.columns:
            df[bool_col] = df[bool_col].fillna(False).astype(bool)

    df = df.sort_values(["session_start_ts_s", "second_ts"]).drop_duplicates(
        subset=["session_id", "second_ts"], keep="last"
    )
    if "book_in_sync" in df.columns:
        df = df[df["book_in_sync"]].copy()
    if df.empty:
        return df

    session_change = df["session_id"].ne(df["session_id"].shift())
    time_gap = df["second_ts"].diff().fillna(1).ne(1)
    heartbeat_break = df["heartbeat_gap"].fillna(False) | (
        df["seconds_since_last_heartbeat"].fillna(max_heartbeat_lag_s + 1) > max_heartbeat_lag_s
    )
    segment_start = session_change | time_gap | heartbeat_break
    df["segment_id"] = segment_start.cumsum().astype(int)
    df["segment_pos"] = df.groupby("segment_id").cumcount().astype(int)

    df["ref_price"] = (
        df["last_trade_price"]
        .fillna(df["mid_price"])
        .fillna(df["microprice_l1"])
        .fillna(df["vamp_5"])
    )
    df = df[np.isfinite(df["ref_price"])].copy()
    df["mid_price"] = df["mid_price"].fillna(df["ref_price"])
    df["log_mid"] = np.log(df["mid_price"].clip(lower=EPS))
    df["log_ref"] = np.log(df["ref_price"].clip(lower=EPS))
    df["ret_1s_raw"] = df.groupby("segment_id")["log_mid"].diff().fillna(0.0)
    df["ret_sq_1s"] = df["ret_1s_raw"] ** 2

    df["book_update_count"] = df["bid_update_count"].fillna(0) + df["ask_update_count"].fillna(0)
    df["add_cancel_imbalance_1s"] = (
        df["bid_add_size"].fillna(0.0)
        - df["bid_cancel_size"].fillna(0.0)
        - df["ask_add_size"].fillna(0.0)
        + df["ask_cancel_size"].fillna(0.0)
    )

    df["candle_start_ts"] = (df["second_ts"] // CANDLE_SECONDS) * CANDLE_SECONDS
    df["second_in_candle"] = (df["second_ts"] - df["candle_start_ts"]).astype(int)
    df["candle_elapsed_s"] = df["second_in_candle"] + 1
    df["time_remaining_s"] = CANDLE_SECONDS - df["candle_elapsed_s"]
    df["time_remaining_frac"] = df["time_remaining_s"] / float(CANDLE_SECONDS)
    df["candle_elapsed_frac"] = df["candle_elapsed_s"] / float(CANDLE_SECONDS)
    candle_group = df.groupby("candle_start_ts", sort=True)
    candle_segment_keys = ["segment_id", "candle_start_ts"]
    candle_segment_group = df.groupby(candle_segment_keys, sort=True)

    trade_high_proxy = df["max_trade_px"].fillna(df["ref_price"])
    trade_low_proxy = df["min_trade_px"].fillna(df["ref_price"])
    df["cum_volume_candle"] = candle_segment_group["trade_volume"].cumsum().fillna(0.0)
    df["cum_notional_candle"] = candle_segment_group["trade_notional"].cumsum().fillna(0.0)
    df["cum_signed_volume_candle"] = candle_segment_group["aggressor_signed_volume"].cumsum().fillna(0.0)
    df["cum_trade_count_candle"] = candle_segment_group["trade_count"].cumsum().fillna(0)
    df["candle_high_so_far"] = trade_high_proxy.groupby([df["segment_id"], df["candle_start_ts"]]).cummax()
    df["candle_low_so_far"] = trade_low_proxy.groupby([df["segment_id"], df["candle_start_ts"]]).cummin()
    df["cum_sq_ret_candle"] = candle_segment_group["ret_sq_1s"].cumsum().fillna(0.0)
    df["candle_realized_vol_so_far"] = np.sqrt(df["cum_sq_ret_candle"])
    df["candle_vwap_so_far"] = np.where(
        df["cum_volume_candle"] > 0.0,
        df["cum_notional_candle"] / df["cum_volume_candle"].clip(lower=EPS),
        df["ref_price"],
    )
    observed_candle_stats = (
        df.groupby(candle_segment_keys, sort=True)
        .apply(
            lambda group: pd.Series(
                {
                    "observed_first_row_second": int(group["second_in_candle"].min()),
                    "observed_candle_first_trade_second": _first_actual_trade_second(group),
                    "observed_candle_open_px": _observed_candle_open(group),
                }
            )
        )
        .reset_index()
    )
    observed_candle_stats["observed_from_candle_start"] = observed_candle_stats["observed_first_row_second"].eq(0)

    candle_stats = (
        candle_group.apply(
            lambda group: pd.Series(
                {
                    "segment_id_first": int(group["segment_id"].iloc[0]),
                    "segment_count": group["segment_id"].nunique(),
                    "row_count": int(group["second_ts"].nunique()),
                    "candle_open_px": _first_valid(group["first_trade_px"]),
                    "candle_close_px": _last_valid(group["last_trade_px"]),
                    "candle_high_px": float(group["max_trade_px"].fillna(group["ref_price"]).max()),
                    "candle_low_px": float(group["min_trade_px"].fillna(group["ref_price"]).min()),
                    "candle_volume": float(group["trade_volume"].fillna(0.0).sum()),
                    "candle_notional": float(group["trade_notional"].fillna(0.0).sum()),
                    "candle_signed_volume": float(group["aggressor_signed_volume"].fillna(0.0).sum()),
                    "candle_rv": float(group["ret_1s_raw"].std(ddof=0) * math.sqrt(CANDLE_SECONDS)),
                }
            )
        )
        .reset_index()
        .sort_values("candle_start_ts")
    )
    candle_stats["valid_complete_candle"] = (
        (candle_stats["segment_count"] == 1)
        & (candle_stats["row_count"] == CANDLE_SECONDS)
        & candle_stats["candle_open_px"].notna()
        & candle_stats["candle_close_px"].notna()
    )
    candle_stats["candle_return"] = np.log(
        candle_stats["candle_close_px"].clip(lower=EPS)
        / candle_stats["candle_open_px"].clip(lower=EPS)
    )
    candle_stats["candle_range"] = (
        candle_stats["candle_high_px"] - candle_stats["candle_low_px"]
    ) / candle_stats["candle_open_px"].clip(lower=EPS)
    complete_candle_mask = candle_stats["valid_complete_candle"].fillna(False)
    context_block_id = (
        candle_stats["segment_id_first"].ne(candle_stats["segment_id_first"].shift())
        | ~complete_candle_mask
        | ~complete_candle_mask.shift(fill_value=False)
    ).cumsum()
    candle_stats["prev_candle_available"] = (
        complete_candle_mask.groupby(context_block_id).shift(1, fill_value=False).astype(int)
    )
    for source_col, prev_col, mean_col in [
        ("candle_return", "prev_candle_return_1", "prev3_candle_return_mean"),
        ("candle_range", "prev_candle_range_1", "prev3_candle_range_mean"),
        ("candle_volume", "prev_candle_volume_1", "prev3_candle_volume_mean"),
    ]:
        prior_values = candle_stats[source_col].where(complete_candle_mask).groupby(context_block_id).shift(1)
        candle_stats[prev_col] = prior_values
        candle_stats[mean_col] = _rolling_mean_by_block(prior_values, context_block_id, window=3)

    df = df.merge(
        observed_candle_stats[
            [
                "segment_id",
                "candle_start_ts",
                "observed_first_row_second",
                "observed_candle_first_trade_second",
                "observed_candle_open_px",
                "observed_from_candle_start",
            ]
        ],
        on=["segment_id", "candle_start_ts"],
        how="left",
    )
    df["candle_open_known"] = (
        df["observed_from_candle_start"].fillna(False)
        & df["observed_candle_open_px"].notna()
        & df["observed_candle_first_trade_second"].notna()
        & df["second_in_candle"].ge(df["observed_candle_first_trade_second"].fillna(np.inf))
    )
    df = df.merge(
        candle_stats[
            [
                "candle_start_ts",
                "valid_complete_candle",
                "candle_open_px",
                "candle_close_px",
                "candle_high_px",
                "candle_low_px",
                "candle_volume",
                "candle_rv",
                "candle_return",
                "candle_range",
                "prev_candle_available",
                "prev_candle_return_1",
                "prev_candle_range_1",
                "prev_candle_volume_1",
                "prev3_candle_return_mean",
                "prev3_candle_range_mean",
                "prev3_candle_volume_mean",
            ]
        ],
        on="candle_start_ts",
        how="left",
    )
    # Consolidate blocks before adding the large batch of engineered feature columns.
    df = df.copy()

    candle_open_known_mask = df["candle_open_known"].fillna(False)
    df["log_mid_over_open"] = np.nan
    df["log_ref_over_open"] = np.nan
    df.loc[candle_open_known_mask, "log_mid_over_open"] = np.log(
        df.loc[candle_open_known_mask, "mid_price"].clip(lower=EPS)
        / df.loc[candle_open_known_mask, "observed_candle_open_px"].clip(lower=EPS)
    )
    df.loc[candle_open_known_mask, "log_ref_over_open"] = np.log(
        df.loc[candle_open_known_mask, "ref_price"].clip(lower=EPS)
        / df.loc[candle_open_known_mask, "observed_candle_open_px"].clip(lower=EPS)
    )
    df["ref_vs_vwap_bps"] = 10_000.0 * (
        df["ref_price"] - df["candle_vwap_so_far"]
    ) / df["candle_vwap_so_far"].clip(lower=EPS)
    df["drawdown_from_high_bps"] = 10_000.0 * (
        df["ref_price"] - df["candle_high_so_far"]
    ) / df["candle_high_so_far"].clip(lower=EPS)
    df["bounce_from_low_bps"] = 10_000.0 * (
        df["ref_price"] - df["candle_low_so_far"]
    ) / df["candle_low_so_far"].clip(lower=EPS)
    df["cum_signed_volume_imbalance_candle"] = np.where(
        df["cum_volume_candle"] > 0.0,
        df["cum_signed_volume_candle"] / df["cum_volume_candle"].clip(lower=EPS),
        0.0,
    )

    df["spread_bps"] = 10_000.0 * df["spread"].fillna(0.0) / df["mid_price"].clip(lower=EPS)
    df["l1_imbalance"] = (
        df["bid_depth_1"].fillna(0.0) - df["ask_depth_1"].fillna(0.0)
    ) / (df["bid_depth_1"].fillna(0.0) + df["ask_depth_1"].fillna(0.0) + EPS)
    df["depth_3_imbalance"] = (
        df["bid_depth_3"].fillna(0.0) - df["ask_depth_3"].fillna(0.0)
    ) / (df["bid_depth_3"].fillna(0.0) + df["ask_depth_3"].fillna(0.0) + EPS)
    df["depth_5_imbalance"] = (
        df["bid_depth_5"].fillna(0.0) - df["ask_depth_5"].fillna(0.0)
    ) / (df["bid_depth_5"].fillna(0.0) + df["ask_depth_5"].fillna(0.0) + EPS)
    df["micro_delta_bps"] = 10_000.0 * (
        df["microprice_l1"].fillna(df["mid_price"]) - df["mid_price"]
    ) / df["mid_price"].clip(lower=EPS)
    df["vamp_delta_bps"] = 10_000.0 * (
        df["vamp_5"].fillna(df["mid_price"]) - df["mid_price"]
    ) / df["mid_price"].clip(lower=EPS)
    df["best_size_log_ratio"] = np.log(
        (df["best_bid_sz"].fillna(0.0) + 1e-6) / (df["best_ask_sz"].fillna(0.0) + 1e-6)
    )
    df["bid_gap_12_bps"] = 10_000.0 * (
        df["bid_px_1"] - df["bid_px_2"]
    ) / df["mid_price"].clip(lower=EPS)
    df["ask_gap_12_bps"] = 10_000.0 * (
        df["ask_px_2"] - df["ask_px_1"]
    ) / df["mid_price"].clip(lower=EPS)
    df["bid_gap_23_bps"] = 10_000.0 * (
        df["bid_px_2"] - df["bid_px_3"]
    ) / df["mid_price"].clip(lower=EPS)
    df["ask_gap_23_bps"] = 10_000.0 * (
        df["ask_px_3"] - df["ask_px_2"]
    ) / df["mid_price"].clip(lower=EPS)

    prev_bid_px = df.groupby("segment_id")["best_bid_px"].shift(1)
    prev_bid_sz = df.groupby("segment_id")["best_bid_sz"].shift(1)
    prev_ask_px = df.groupby("segment_id")["best_ask_px"].shift(1)
    prev_ask_sz = df.groupby("segment_id")["best_ask_sz"].shift(1)
    valid_prev = prev_bid_px.notna() & prev_ask_px.notna()
    df["ofi_l1_1s"] = 0.0
    df.loc[valid_prev, "ofi_l1_1s"] = (
        np.where(
            df.loc[valid_prev, "best_bid_px"] >= prev_bid_px[valid_prev],
            df.loc[valid_prev, "best_bid_sz"].fillna(0.0),
            0.0,
        )
        - np.where(
            df.loc[valid_prev, "best_bid_px"] <= prev_bid_px[valid_prev],
            prev_bid_sz[valid_prev].fillna(0.0),
            0.0,
        )
        - np.where(
            df.loc[valid_prev, "best_ask_px"] <= prev_ask_px[valid_prev],
            df.loc[valid_prev, "best_ask_sz"].fillna(0.0),
            0.0,
        )
        + np.where(
            df.loc[valid_prev, "best_ask_px"] >= prev_ask_px[valid_prev],
            prev_ask_sz[valid_prev].fillna(0.0),
            0.0,
        )
    )
    df["depth_ofi_5_1s"] = df.groupby("segment_id")["bid_depth_5"].diff().fillna(0.0) - df.groupby("segment_id")["ask_depth_5"].diff().fillna(0.0)

    cyclical = hour_day_cyclical_features(df["second_ts"].astype(int).tolist())
    for name, values in cyclical.items():
        df[name] = values

    for window in ROLLING_WINDOWS:
        df[f"ret_{window}s"] = df.groupby("segment_id")["log_mid"].diff(window).fillna(0.0)
        per_sec_std = _group_rolling_std(df, "segment_id", "ret_1s_raw", window).fillna(0.0)
        df[f"rv_{window}s"] = per_sec_std * math.sqrt(window)
        trade_volume_sum = _group_rolling_sum(df, "segment_id", "trade_volume", window).fillna(0.0)
        signed_volume_sum = _group_rolling_sum(df, "segment_id", "aggressor_signed_volume", window).fillna(0.0)
        df[f"trade_volume_{window}s"] = trade_volume_sum
        df[f"signed_volume_imbalance_{window}s"] = np.where(
            trade_volume_sum.abs() > 0.0,
            signed_volume_sum / trade_volume_sum.clip(lower=EPS),
            0.0,
        )
        df[f"trade_count_{window}s"] = _group_rolling_sum(df, "segment_id", "trade_count", window).fillna(0.0)
        df[f"large_trade_count_{window}s"] = _group_rolling_sum(df, "segment_id", "large_trade_count", window).fillna(0.0)
        df[f"ofi_l1_{window}s"] = _group_rolling_sum(df, "segment_id", "ofi_l1_1s", window).fillna(0.0)
        df[f"depth_ofi_5_{window}s"] = _group_rolling_sum(df, "segment_id", "depth_ofi_5_1s", window).fillna(0.0)
        df[f"book_update_count_{window}s"] = _group_rolling_sum(df, "segment_id", "book_update_count", window).fillna(0.0)
        df[f"add_cancel_imbalance_{window}s"] = _group_rolling_sum(
            df, "segment_id", "add_cancel_imbalance_1s", window
        ).fillna(0.0)

    # Defragment again before the final readiness/label columns to keep live scoring logs quiet.
    df = df.copy()

    per_sec_std_300 = _group_rolling_std(df, "segment_id", "ret_1s_raw", 300).fillna(0.0)
    expected_remaining_std = per_sec_std_300 * np.sqrt(df["time_remaining_s"].clip(lower=1.0))
    df["z_open_remaining_300"] = np.nan
    z_mask = candle_open_known_mask & (expected_remaining_std > 0.0)
    df.loc[z_mask, "z_open_remaining_300"] = (
        df.loc[z_mask, "log_ref_over_open"] / expected_remaining_std.loc[z_mask].clip(lower=EPS)
    )
    df.loc[candle_open_known_mask & ~z_mask, "z_open_remaining_300"] = 0.0

    df["prev_candle_available"] = df["prev_candle_available"].fillna(0).astype(int)
    prev_fill_zero = [
        "prev_candle_return_1",
        "prev_candle_range_1",
        "prev_candle_volume_1",
        "prev3_candle_return_mean",
        "prev3_candle_range_mean",
        "prev3_candle_volume_mean",
    ]
    for column in prev_fill_zero:
        df[column] = df[column].fillna(0.0)

    df["model_ready"] = (df["segment_pos"] >= max(warmup_s - 1, max(ROLLING_WINDOWS) - 1)).astype(int)
    df["ready_for_scoring"] = ((df["model_ready"] == 1) & df["candle_open_known"]).astype(int)
    df["sample_weight"] = 0.0

    if attach_labels:
        df["target_green"] = np.where(
            df["candle_close_px"] > df["candle_open_px"],
            1.0,
            np.where(df["candle_close_px"] < df["candle_open_px"], 0.0, np.nan),
        )
        df["label_available"] = df["valid_complete_candle"].fillna(False) & df["target_green"].notna()
        df["is_trainable"] = (df["ready_for_scoring"] == 1) & df["label_available"]
        trainable_rows_per_candle = df.groupby("candle_start_ts")["is_trainable"].transform("sum")
        df["sample_weight"] = np.where(
            df["is_trainable"],
            1.0 / trainable_rows_per_candle.clip(lower=1),
            0.0,
        )
    else:
        df["target_green"] = np.nan
        df["label_available"] = False
        df["is_trainable"] = False

    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


def build_dataset(
    input_path: str | Path,
    output_dataset_path: str | Path,
    *,
    warmup_s: int = 300,
    max_heartbeat_lag_s: int = 2,
    metadata_output_path: str | Path | None = None,
) -> DatasetBuildResult:
    raw = read_snapshot_directory(input_path)
    features = build_feature_frame(
        raw,
        warmup_s=warmup_s,
        max_heartbeat_lag_s=max_heartbeat_lag_s,
        attach_labels=True,
    )
    save_dataframe(features, output_dataset_path)

    candle_summary = (
        features.groupby("candle_start_ts")["valid_complete_candle"]
        .max()
        .fillna(False)
    )
    summary = {
        "feature_version": FEATURE_VERSION,
        "rows_total": int(len(features)),
        "rows_trainable": int(features["is_trainable"].sum()),
        "candle_count_seen": int(features["candle_start_ts"].nunique()),
        "candle_count_complete": int(candle_summary.sum()),
        "segment_count": int(features["segment_id"].nunique()),
        "time_range": {
            "start_second_ts": int(features["second_ts"].min()) if not features.empty else None,
            "end_second_ts": int(features["second_ts"].max()) if not features.empty else None,
        },
    }
    if metadata_output_path is not None:
        write_json(metadata_output_path, summary)
    return DatasetBuildResult(frame=features, summary=summary)


def summarize_snapshots(input_path: str | Path, *, max_heartbeat_lag_s: int = 2) -> dict:
    raw = read_snapshot_directory(input_path)
    if raw.empty:
        return {"rows": 0, "sessions": 0, "files": 0}
    files = discover_snapshot_files(input_path)
    raw = raw.sort_values(["session_start_ts_s", "second_ts"]).drop_duplicates(
        subset=["session_id", "second_ts"], keep="last"
    )
    session_gaps = raw.groupby("session_id")["second_ts"].diff().fillna(1)
    gap_rows = int((session_gaps > 1).sum())
    heartbeat_gaps = int(raw["heartbeat_gap"].fillna(False).sum()) if "heartbeat_gap" in raw.columns else 0
    summary = {
        "rows": int(len(raw)),
        "sessions": int(raw["session_id"].nunique()),
        "files": int(len(files)),
        "start_second_ts": int(raw["second_ts"].min()),
        "end_second_ts": int(raw["second_ts"].max()),
        "gap_rows": gap_rows,
        "heartbeat_gap_rows": heartbeat_gaps,
        "approx_complete_candles": int(
            raw.groupby((raw["second_ts"] // CANDLE_SECONDS) * CANDLE_SECONDS)["second_ts"].nunique().eq(CANDLE_SECONDS).sum()
        ),
    }
    return summary
