"""
MLOps Pipeline - run.py
Processes cryptocurrency OHLCV data, calculates rolling mean,
generates signals, and outputs structured metrics.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    """Configure logging to write to both file and stdout."""
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S")

    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Stdout handler
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Load and validate the YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError("Config file is empty or invalid YAML.")

    required_keys = ["seed", "window", "version"]
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")

    logger.info(f"Config loaded: seed={config['seed']}, "
                f"window={config['window']}, version={config['version']}")
    return config


def load_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load and validate the input CSV file."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Invalid CSV file format: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV file is empty.")

    if "close" not in df.columns:
        raise ValueError("Required column 'close' is missing from the dataset.")

    logger.info(f"Data loaded: {len(df)} rows")
    return df


def compute_rolling_mean(df: pd.DataFrame, window: int,
                         logger: logging.Logger) -> pd.DataFrame:
    """Calculate rolling mean on the close column."""
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window).mean()
    logger.info(f"Rolling mean calculated with window={window}")
    return df


def generate_signals(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """Generate buy/hold signals based on close vs rolling mean."""
    df = df.copy()
    # Rows without a rolling mean (initial window - 1 rows) get signal 0
    df["signal"] = np.where(
        df["rolling_mean"].isna(),
        0,
        np.where(df["close"] > df["rolling_mean"], 1, 0)
    )
    logger.info("Signals generated")
    return df


def write_output(output_path: str, payload: dict) -> None:
    """Write the metrics payload as JSON to the output file."""
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def main() -> int:
    start_time = time.time()

    parser = argparse.ArgumentParser(description="MLOps batch pipeline")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path for log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    logger.info("Job started")

    config: dict = {}
    try:
        # 1. Load configuration
        config = load_config(args.config, logger)
        seed = int(config["seed"])
        window = int(config["window"])
        version = str(config["version"])

        # 2. Set random seed for reproducibility
        np.random.seed(seed)

        # 3. Load input data
        df = load_data(args.input, logger)

        # 4. Compute rolling mean
        df = compute_rolling_mean(df, window, logger)

        # 5. Generate signals
        df = generate_signals(df, logger)

        # 6. Calculate metrics
        rows_processed = len(df)
        signal_rate = round(float(df["signal"].mean()), 4)
        latency_ms = int((time.time() - start_time) * 1000)

        logger.info(f"Metrics: signal_rate={signal_rate}, "
                    f"rows_processed={rows_processed}")
        logger.info(f"Job completed successfully in {latency_ms}ms")

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        write_output(args.output, metrics)
        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as exc:
        latency_ms = int((time.time() - start_time) * 1000)
        logger.error(f"Job failed: {exc}")

        version = "v1"
        if config.get("version"):
            version = str(config["version"])

        error_payload = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }
        try:
            write_output(args.output, error_payload)
        except Exception:
            pass
        print(json.dumps(error_payload, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
