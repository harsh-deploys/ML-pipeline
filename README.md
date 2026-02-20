# MLOps Pipeline

A miniature MLOps-style batch pipeline that processes cryptocurrency OHLCV data,
computes a rolling mean on the `close` price, generates trading signals, and emits
structured JSON metrics — all with comprehensive logging and full Docker support.

---

## Setup Instructions

```bash
# Install dependencies
pip install -r requirements.txt
```

---

## Local Execution

```bash
# Run locally
python run.py --input data.csv --config config.yaml \
    --output metrics.json --log-file run.log
```

---

## Docker Instructions

```bash
# Build the Docker image
docker build -t mlops-task .

# Run the container
docker run --rm mlops-task
```

---

## Expected Output

After a successful run, `metrics.json` will contain:

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4984,
  "latency_ms": 16,
  "seed": 42,
  "status": "success"
}
```

---

## Dependencies

| Package  | Version  | Purpose                        |
|----------|----------|--------------------------------|
| pandas   | 2.0.3    | CSV loading and rolling mean   |
| numpy    | 1.24.3   | Numerical operations and seed  |
| pyyaml   | 6.0.1    | YAML configuration loading     |

---

## Configuration (`config.yaml`)

| Field   | Value | Description                         |
|---------|-------|-------------------------------------|
| seed    | 42    | NumPy random seed for reproducibility |
| window  | 5     | Rolling mean window size            |
| version | "v1"  | Pipeline version tag                |

---

## Pipeline Steps

1. **Config Loading** — reads `config.yaml`, extracts `seed`, `window`, `version`.
2. **Data Ingestion** — loads `data.csv`, validates existence and required columns.
3. **Rolling Mean** — computes rolling mean on `close` with the configured window.
4. **Signal Generation** — assigns `signal=1` when `close > rolling_mean`, else `0`.
5. **Metrics Calculation** — computes `signal_rate` (mean of signals) and `latency_ms`.
6. **Output** — writes JSON metrics to `--output` and logs to `--log-file`.
