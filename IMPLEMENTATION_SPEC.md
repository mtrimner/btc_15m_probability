# Implementation spec: Coinbase BTC-USD 15m candle green/red probability

## 1. Goal

Produce a live probability score, updated every second during the current 15-minute Coinbase BTC-USD candle, for:

- `P(candle closes green)`
- `P(candle closes red) = 1 - P(green)`

The design must be:

- accurate enough to materially improve over a pure heuristic signal,
- robust to laptop shutdowns, reconnects, and partial data collection,
- compact enough to store for weeks on a laptop,
- deployable into the existing Rust Kalshi bot without large infrastructure.

## 2. Chosen design

### 2.1 Why 1-second snapshots instead of raw firehose forever

The recorder consumes Coinbase websocket data in real time, keeps the current order book in memory, and writes **1-second state snapshots** to disk.

This is the right compromise because it:

- preserves the information the model needs,
- avoids storing every raw `level2` message forever,
- makes feature engineering reproducible,
- keeps storage manageable for long recording windows.

Optional raw `jsonl.gz` capture is supported for debugging, but it should be treated as short-retention.

### 2.2 Why elastic-net logistic regression first

This implementation uses a **calibrated elastic-net logistic regression** as the deployable model because it is:

- easy to score in Rust,
- stable on small and medium datasets,
- naturally probabilistic,
- strong enough when supplied with good microstructure features.

This is the production baseline. Once you have more data, you can benchmark tree models offline, but keep the logistic model as the reference deployment path.

## 3. Data sources

The recorder subscribes to these Coinbase Advanced Trade websocket channels:

- `level2`
- `market_trades`
- `heartbeats`

The implementation assumes:

- the order book is maintained from `level2` snapshot + updates,
- `market_trades.side` is the **maker side**, so aggressor flow is the opposite,
- `heartbeats` are used to detect silent data loss and keep subscriptions alive.

## 4. Recorder specification

### 4.1 File

- `scripts/record_coinbase_ws.py`
- core logic: `btc15m_prob/recorder_core.py`

### 4.2 Output

The recorder emits one row per second with a small default lag (`emit_lag_s = 2`) so exchange-timestamped trades and level2 updates can still land in the correct historical second.

Each emitted row contains:

- session metadata,
- heartbeat/gap state,
- trade aggregates for the second,
- order-book state at the second close,
- order-book flow aggregates for the second.

### 4.3 Core per-second fields

Trade state:

- `first_trade_px`, `last_trade_px`, `max_trade_px`, `min_trade_px`
- `trade_count`, `trade_volume`, `trade_notional`
- `aggressor_buy_volume`, `aggressor_sell_volume`
- `aggressor_signed_volume`
- `aggressor_buy_count`, `aggressor_sell_count`
- `large_trade_count`

Book state:

- `best_bid_px`, `best_bid_sz`, `best_ask_px`, `best_ask_sz`
- `mid_price`, `spread`, `microprice_l1`, `vamp_5`
- `bid_depth_1`, `ask_depth_1`, `bid_depth_3`, `ask_depth_3`, `bid_depth_5`, `ask_depth_5`
- top five levels on both sides: `bid_px_i`, `bid_sz_i`, `ask_px_i`, `ask_sz_i`

Book flow state:

- `bid_update_count`, `ask_update_count`
- `bid_add_size`, `bid_cancel_size`
- `ask_add_size`, `ask_cancel_size`

Health state:

- `session_id`
- `session_start_ts_s`
- `reconnect_index`
- `book_in_sync`
- `heartbeat_counter`
- `heartbeat_gap`
- `seconds_since_last_heartbeat`
- `seconds_since_last_trade`

## 5. Gap handling rules

This is one of the most important parts of the whole pipeline.

### 5.1 Segment boundaries

A new contiguous data segment begins when any of the following happens:

- `session_id` changes,
- one or more seconds are missing,
- `heartbeat_gap == true`,
- heartbeat lag exceeds the configured threshold,
- the order book is not in sync.

### 5.2 Training exclusion rules

A candle is trainable only if:

- it contains **exactly 900 distinct second rows**,
- all rows in the candle belong to **one segment**,
- candle open and close are both known from trades,
- the row is past the feature warmup period.

This means any candle touched by a shutdown/restart gap is dropped automatically.

### 5.3 Why this matters

If your laptop shuts down mid-recording, the pipeline will not silently stitch together broken candles. It will drop damaged candles and continue cleanly from the next valid segment.

## 6. Label definition

The label is based on Coinbase trade-defined candle color:

- `green = 1` if final candle close > candle open
- `red = 0` if final candle close < candle open
- doji candles are dropped

Candle open = first trade price inside the 15-minute bucket.  
Candle close = last trade price inside the 15-minute bucket.

## 7. Feature set

### 7.1 Current candle state

- `time_remaining_frac`
- `candle_elapsed_frac`
- `log_mid_over_open`
- `log_ref_over_open`
- `ref_vs_vwap_bps`
- `drawdown_from_high_bps`
- `bounce_from_low_bps`
- `cum_volume_candle`
- `cum_signed_volume_imbalance_candle`
- `cum_trade_count_candle`
- `candle_realized_vol_so_far`
- `z_open_remaining_300`

### 7.2 Book state features

- `spread_bps`
- `l1_imbalance`
- `depth_3_imbalance`
- `depth_5_imbalance`
- `micro_delta_bps`
- `vamp_delta_bps`
- `best_size_log_ratio`
- `bid_gap_12_bps`, `ask_gap_12_bps`
- `bid_gap_23_bps`, `ask_gap_23_bps`

### 7.3 Previous candle context

- `prev_candle_available`
- `prev_candle_return_1`
- `prev_candle_range_1`
- `prev_candle_volume_1`
- `prev3_candle_return_mean`
- `prev3_candle_range_mean`
- `prev3_candle_volume_mean`

### 7.4 Cyclical time context

- `hour_utc_sin`, `hour_utc_cos`
- `dow_sin`, `dow_cos`

### 7.5 Rolling windows

For each of `5s`, `15s`, `60s`, `300s`:

- `ret_{window}s`
- `rv_{window}s`
- `trade_volume_{window}s`
- `signed_volume_imbalance_{window}s`
- `trade_count_{window}s`
- `large_trade_count_{window}s`
- `ofi_l1_{window}s`
- `depth_ofi_5_{window}s`
- `book_update_count_{window}s`
- `add_cancel_imbalance_{window}s`

## 8. Training procedure

### 8.1 File

- `scripts/train_probability_model.py`

### 8.2 Split logic

Rows are split by **candle**, not randomly.

Order of candles is preserved and split into:

- train
- calibration
- test

This prevents leakage from having seconds from the same candle on both sides of the split.

### 8.3 Model

- `StandardScaler`
- `LogisticRegression(solver="saga", l1_ratio=..., C=...)`

### 8.4 Sample weighting

Each row receives:

- `sample_weight = 1 / rows_in_candle`

This prevents a single candle from dominating solely because it contributes many rows.

### 8.5 Calibration

Predicted probabilities are calibrated with isotonic regression:

- global calibrator
- optional per-remaining-time buckets

Buckets:

- `0–60s`
- `60–300s`
- `300–600s`
- `600–900s`

If the calibration split is empty or contains only one class, calibration falls back to identity and the raw probabilities are used unchanged.

## 9. Model artifact

The exported `model.json` contains:

- ordered `feature_names`
- `scaler_mean`
- `scaler_scale`
- logistic `coefficients`
- `intercept`
- calibration mappings
- training metadata

This is the artifact the Rust bot should consume.

## 10. Live scoring

### 10.1 File

- `scripts/live_score_from_ws.py`

### 10.2 Behavior

- keeps a rolling history buffer in memory,
- rebuilds the latest feature row every second,
- emits `ready=false` until warmup is complete,
- then prints `prob_green_raw`, `prob_green`, `prob_red` every second.

### 10.3 Warmup

The live scorer waits for at least the longest feature window plus the configured warmup. This prevents startup probabilities from being generated off partial history.

## 11. Recommended operating procedure

### 11.1 Smoke test first

1. Record 3–4 hours if you want the trainer to succeed too.
2. Run `inspect_recordings.py`.
3. Build the dataset.
4. Train and export the model.
5. Run the live scorer.

Shorter runs are still useful for recorder and dataset smoke tests, but the trainer currently needs at least 10 complete candles and short runs usually lose the partial first and last candles.

Only after that should you start a multi-week recording job.

### 11.2 Long recording run

Once the smoke test is stable, record longer:

- keep raw logs optional and short-retention,
- keep snapshot storage as the primary retained dataset,
- keep recordings under a tree separate from built datasets and model artifacts,
- retrain periodically and compare metrics.

Recommended layout:

```text
data/
  recordings/
    run_01/
      snapshots/
      raw/
    run_02/
      snapshots/
      raw/
  datasets/
  artifacts/
  runtime/
```

`build_training_dataset.py` recursively reads snapshot files under the supplied input path, so it should be pointed at `data/recordings` or an individual `run_xx/snapshots` directory, not at a parent folder that also contains built dataset `.parquet` files.

## 12. Rust integration plan

### 12.1 Immediate path: sidecar

Run `live_score_from_ws.py` as a separate process and read one JSON line per second from stdout or a log file.

Advantages:

- fastest to integrate,
- easiest to debug,
- lets you verify the probability stream before porting features into Rust.

### 12.2 Native path: JSON scorer in Rust

Reimplement these steps in Rust:

1. compute the same features in the same order,
2. standardize with `scaler_mean` / `scaler_scale`,
3. apply the logistic linear score,
4. pass the raw probability through the correct calibration mapping.

Because the deployable model is logistic + isotonic mappings, this native port is practical.

## 13. Known limitations of v1

- no offline tree-model benchmark is included yet,
- only top-five book depth is retained,
- no raw-message replay system is provided,
- calibration quality will be unstable on very short datasets.

These are acceptable for the first production-capable version.

## 14. Files delivered

- `btc15m_prob/recorder_core.py`
- `btc15m_prob/orderbook.py`
- `btc15m_prob/storage.py`
- `btc15m_prob/dataset_core.py`
- `btc15m_prob/model_core.py`
- `scripts/record_coinbase_ws.py`
- `scripts/inspect_recordings.py`
- `scripts/build_training_dataset.py`
- `scripts/train_probability_model.py`
- `scripts/live_score_from_ws.py`
- `AGENTS.md`
- `README.md`
- `IMPLEMENTATION_SPEC.md`
- `requirements.txt`
