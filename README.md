# BTC-USD 15m candle probability pipeline

This package adds a **record → build dataset → train → live score** workflow for predicting whether the current Coinbase BTC-USD 15-minute candle will close **green** or **red**.

The current implementation is intentionally optimized for **reliability, laptop-scale storage, and Rust integration**, not maximum model complexity.

## What is included

- a Coinbase websocket recorder that stores **compact 1-second snapshots** instead of keeping the full firehose forever,
- strict **gap detection** so shutdowns/restarts do not silently poison training,
- feature engineering for current-candle state, recent trade flow, and order-book flow,
- a calibrated **elastic-net logistic regression** model exported to `model.json`,
- a live scorer that can run as a Python sidecar while you wire the same model into Rust.

## Quick start

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Record a short test session

```bash
python scripts/record_coinbase_ws.py \
  --output-dir ./data/snapshots \
  --raw-dir ./data/raw \
  --format parquet
```

Stop it after a couple of hours with `Ctrl-C`.

The recorder emits rows with a small default lag of 2 seconds so exchange-timestamped trades and level2 updates can still be assigned to the correct second.

### 2. Inspect the recording

```bash
python scripts/inspect_recordings.py ./data/snapshots
```

This gives you a quick sanity check before you commit to a 30-day recording run.

### 3. Build a trainable dataset

```bash
python scripts/build_training_dataset.py \
  ./data/snapshots \
  ./data/datasets/btc15m_train.parquet \
  --metadata-output ./data/datasets/btc15m_train.metadata.json
```

### 4. Train the probability model

```bash
python scripts/train_probability_model.py \
  ./data/datasets/btc15m_train.parquet \
  --output-dir ./artifacts/model_v1
```

Artifacts written to `./artifacts/model_v1`:

- `model.json` – deployable logistic model + scaler + optional calibration mappings
- `metrics.json` – raw vs calibrated metrics
- `coefficients.csv` – feature coefficients sorted by absolute value

### 5. Run live scoring

```bash
python scripts/live_score_from_ws.py \
  --model ./artifacts/model_v1/model.json \
  --record-dir ./runtime/snapshots \
  --output-jsonl ./runtime/live_probs.jsonl
```

This prints one JSON line per second once the model warmup is ready. The live probabilities are intentionally delayed by a small default lag of 2 seconds so the underlying snapshots stay correctly bucketed by exchange event time.

Example output:

```json
{"second_ts": 1710000000, "candle_start_ts": 1709999700, "time_remaining_s": 531, "ready": true, "prob_green_raw": 0.58, "prob_green": 0.61, "prob_red": 0.39}
```

## Storage strategy

Preferred format is **Parquet** when `pyarrow` is installed. If you do not want that dependency, the recorder can fall back to `csv.gz`:

```bash
python scripts/record_coinbase_ws.py --output-dir ./data/snapshots --format csv.gz
```

The important design choice is that the recorder stores **1-second derived state**, not the full raw order book/update stream permanently. That keeps storage practical on a laptop.

## Recommended directory layout

For longer collection runs, keep recordings separate from built datasets and trained artifacts:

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

This matters because `build_training_dataset.py` recursively reads `.parquet` and `.csv.gz` files under the input path. Point it at `./data/recordings`, not a parent folder that also contains built datasets or model artifacts.

## Short test runs vs long recording runs

You do **not** need 30 days of data to test the pipeline.

A short run is enough to verify the recorder and dataset builder, but **3–4 hours is the practical minimum if you also want the trainer to succeed**. The trainer currently expects at least 10 complete candles, and short runs usually lose partial first/last candles.

That longer smoke test is enough to verify that:

- the recorder stays connected,
- gap handling works,
- complete candles are detected correctly,
- the dataset builder runs,
- training/export succeeds.

Once that works, leave the recorder running longer.

On very short datasets, `prob_green_raw` will usually be the more informative live number. Bucketed isotonic calibration can be unstable until you have materially more data.

## Integration into Rust

Two practical paths are supported:

1. **Immediate path**: run `live_score_from_ws.py` as a sidecar process and read its JSON output from Rust.
2. **Native path**: reimplement the small logistic scorer in Rust using `model.json`.

`model.json` contains:

- ordered `feature_names`
- `scaler_mean`
- `scaler_scale`
- logistic `coefficients`
- `intercept`
- per-time-bucket isotonic calibration mappings

That makes the native Rust port straightforward.

## Important note

This is **v1** of the production path and purposely chooses a deployable model family first. Once you have enough data, you can benchmark tree models offline, but keep the logistic model as the reliability baseline.
