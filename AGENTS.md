# AGENTS.md

This file is a handoff for new AI/code-assistant context windows working on the **Coinbase BTC-USD 15m candle probability pipeline** that will feed the Rust `kalshi_bot`.

## What this project is

The existing Rust bot is a **Coinbase-informed Kalshi maker** for Bitcoin binary markets. It already uses Coinbase BTC-USD state as an external signal, but the current fair value is a **heuristic**, not a calibrated live probability model.

This Python package adds a new component:

- a **live probability model** for whether the current Coinbase BTC-USD 15-minute candle will close **green** or **red**,
- updated every second,
- using Coinbase websocket data only,
- designed to be stored, trained, exported, and integrated into the Rust bot.

## The production intention

This package is not meant to replace the entire Rust trading bot.

It is meant to provide either:

1. a **Python sidecar** that emits live `prob_green` / `prob_red` every second, or
2. a **Rust-portable model artifact** (`model.json`) that the Rust bot can score natively.

The first production target is the simplest reliable path:

- **elastic-net logistic regression**
- **post-hoc isotonic calibration by time remaining bucket**
- **1-second Coinbase state snapshots** stored to disk

This is the v1 deployable baseline.

## Repo / file map

### Top-level docs

- `README.md`
  - quick start and command examples
- `IMPLEMENTATION_SPEC.md`
  - full technical spec
- `AGENTS.md`
  - this handoff file
- `requirements.txt`
  - Python dependencies

### Core package

- `btc15m_prob/constants.py`
  - candle length, feature version, rolling windows, calibration buckets
- `btc15m_prob/utils.py`
  - time helpers, JSON helpers, cyclical time features
- `btc15m_prob/orderbook.py`
  - in-memory Coinbase level2 book
- `btc15m_prob/storage.py`
  - Parquet / CSV.GZ snapshot writing and reading
- `btc15m_prob/recorder_core.py`
  - websocket recorder and per-second snapshot builder
- `btc15m_prob/dataset_core.py`
  - feature engineering, gap handling, label creation
- `btc15m_prob/model_core.py`
  - model JSON format, calibration mappings, scoring helpers

### CLI scripts

- `scripts/record_coinbase_ws.py`
  - collect 1-second snapshots from Coinbase
- `scripts/inspect_recordings.py`
  - summarize recording quality and approximate complete candles
- `scripts/build_training_dataset.py`
  - turn snapshot files into a trainable labeled dataset
- `scripts/train_probability_model.py`
  - train/export the calibrated logistic model
- `scripts/live_score_from_ws.py`
  - live websocket scoring using the exported model

## Core architecture

### Step 1: Record compact 1-second snapshots

The recorder subscribes to Coinbase websocket channels:

- `level2`
- `market_trades`
- `heartbeats`

It maintains the live order book in memory and writes **one row per second** containing:

- trade aggregates for that second,
- order-book state at second close,
- order-book flow aggregates for that second,
- session / heartbeat / gap state.

Important: the primary retained dataset is **not** the raw firehose. It is the **derived 1-second snapshot stream**.

Optional raw `jsonl.gz` logging exists for debugging only.

### Step 2: Build a strict training dataset

The dataset builder turns snapshot rows into model features and labels.

It is intentionally strict:

- shutdown/reconnect gaps create new segments,
- broken candles are dropped,
- incomplete candles are dropped,
- warmup rows are dropped.

This avoids training on corrupted sequences.

### Step 3: Train and export a deployable model

The model is:

- `StandardScaler`
- `LogisticRegression(solver="saga", l1_ratio=..., C=...)`
- isotonic calibration by time-remaining bucket

Artifacts:

- `model.json`
- `metrics.json`
- `coefficients.csv`

### Step 4: Live score

The live scorer keeps a rolling history buffer, rebuilds the latest feature row every second, and emits:

- `prob_green_raw`
- `prob_green`
- `prob_red`

## Most important design decisions

### 1. Why logistic first, not trees or deep nets

The logistic model is chosen first because:

- it is easy to export to Rust,
- it is stable on smaller datasets,
- it gives a clean probabilistic output,
- it is good enough to validate whether the feature pipeline works.

Future tree-model benchmarks are allowed, but **do not replace the logistic path until you can prove an out-of-sample improvement and still deploy it cleanly**.

### 2. Why current-candle state + flow + context

The model does **not** use only indicators and it does **not** use only the current candle.

It uses three layers of information:

- **current candle state**
  - where the candle stands relative to its open, VWAP, high, low, etc.
- **recent microstructure flow**
  - signed trade flow, OFI, book update pressure, add/cancel imbalance
- **previous context**
  - previous candle return/range/volume and rolling time context

That is the intended feature mix.

### 3. Why gap handling is non-negotiable

The user explicitly said the laptop may shut down during recording.

Therefore:

- any candle spanning a gap must be dropped,
- reconnects start a new `session_id`,
- candles need all 900 seconds from a single segment to be trainable.

Do **not** “repair” broken candles by forward-filling across a shutdown.

## Snapshot schema: what is stored every second

### Health / segmentation columns

- `session_id`
- `session_start_ts_s`
- `reconnect_index`
- `book_in_sync`
- `heartbeat_counter`
- `heartbeat_gap`
- `seconds_since_last_heartbeat`
- `seconds_since_last_trade`

### Trade columns

- `last_trade_price`
- `first_trade_px`, `last_trade_px`, `max_trade_px`, `min_trade_px`
- `trade_count`
- `trade_volume`
- `trade_notional`
- `aggressor_buy_volume`, `aggressor_sell_volume`
- `aggressor_signed_volume`
- `aggressor_buy_count`, `aggressor_sell_count`
- `large_trade_count`

### Book flow columns

- `bid_update_count`, `ask_update_count`
- `bid_add_size`, `bid_cancel_size`
- `ask_add_size`, `ask_cancel_size`

### Book state columns

- `best_bid_px`, `best_bid_sz`, `best_ask_px`, `best_ask_sz`
- `mid_price`, `spread`, `microprice_l1`, `vamp_5`
- `bid_depth_1`, `ask_depth_1`
- `bid_depth_3`, `ask_depth_3`
- `bid_depth_5`, `ask_depth_5`
- top 5 ladder prices/sizes for both sides

## Label definition

Target label:

- `1` = final candle close > candle open
- `0` = final candle close < candle open
- doji dropped

Candle open and close come from **trade prices**, not from the mid.

## Feature engineering rules

The canonical feature builder is:

- `btc15m_prob/dataset_core.py`
- function: `build_feature_frame(...)`

Any future changes to feature logic must keep these two paths aligned:

1. offline dataset creation
2. live scoring

Do **not** create separate inconsistent feature builders.

### Feature groups currently included

- current-candle state
- book state
- previous candle context
- cyclical time context
- rolling windows at 5s / 15s / 60s / 300s

The ordered feature list used for training and export is `FEATURE_COLUMNS` in `dataset_core.py`.

If you change feature names or ordering, you must update:

- `FEATURE_COLUMNS`
- training
- live scoring
- Rust integration code or sidecar consumer expectations

## Training and evaluation behavior

The trainer only uses rows where:

- `model_ready == 1`
- `label_available == true`
- `is_trainable == true`

Splits are by **candle order**, not random rows.

Current split layout:

- early candles → train
- next candles → calibration
- latest candles → test

If a very short test run produces too few candles, the trainer should still allow a smoke test when there are enough complete candles, but the metrics are not trustworthy yet.

## Calibration

Calibration is bucketed by `time_remaining_s`:

- `0–60s`
- `60–300s`
- `300–600s`
- `600–900s`

If a bucket has too few samples or only one class, it falls back to the global calibrator.
If the whole calibration split is empty or single-class, calibration falls back to identity and raw probabilities are left unchanged.

## Model JSON contract

`model.json` contains:

- `feature_names`
- `scaler_mean`
- `scaler_scale`
- `coefficients`
- `intercept`
- `calibration`
- `metadata`

This file is the contract for Rust integration.

### Rust scoring steps

To reproduce the model in Rust:

1. build the same feature vector in the same order,
2. standardize each feature,
3. compute the logistic linear score,
4. convert to raw probability,
5. apply the appropriate calibration mapping for the current `time_remaining_s` bucket.

## Recommended operating procedure

### First pass / smoke test

1. Run recorder for 3–4 hours if you also want the trainer to succeed.
2. Run `inspect_recordings.py`.
3. Build dataset.
4. Train the model.
5. Run live scorer.

This confirms the entire pipeline works before spending 30 days on data collection.

### Longer collection

Once smoke-tested:

- leave the recorder running longer,
- keep the snapshot files as the main retained dataset,
- keep recordings under a directory tree separate from built datasets and model artifacts,
- retrain periodically,
- compare metrics across runs.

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

Important: `build_training_dataset.py` recursively reads `.parquet` and `.csv.gz` files under its input path. Point it at `data/recordings` or an individual `run_xx/snapshots` directory, not at a parent folder that also contains built datasets.

## Common gotchas

### 1. Don’t confuse raw trade side with aggressor side

Coinbase `market_trades.side` is interpreted here as **maker side**. The aggressor side is the opposite.

### 2. Don’t bridge across reconnects

The whole point of `session_id`, `heartbeat_gap`, and segment logic is to avoid accidental stitching across missing time.

### 3. Don’t train on incomplete candles

Partial first/last candles in a recording session should usually be dropped.

### 4. Don’t silently change feature order

`model.json` depends on the exact feature order.

### 5. Don’t assume the v1 model is the final best model

The logistic model is the **deployment baseline**, not the final research ceiling.

## Future work that is acceptable

- benchmark tree models offline against the logistic baseline,
- add richer depth features if storage still stays manageable,
- add better evaluation reports and reliability plots,
- add a native Rust scorer once the feature logic stabilizes.

## One-sentence summary

This package adds a **gap-aware, laptop-friendly, Coinbase-only probability pipeline** that records compact 1-second BTC-USD state, trains a calibrated 15-minute candle green/red model, and exports a model artifact that can feed the Rust Kalshi bot.
