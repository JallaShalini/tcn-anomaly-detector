"""Data preprocessing script for the TCN anomaly detector.

Core responsibilities (requirement 3):

* Download the configured time-series dataset into ``data/raw``.
* Load it into a pandas DataFrame with a time index and float features.
* Fit a scaler on the training portion of the data and apply it.
* Window the scaled series into fixed-length sequences.
* Split into training and test windows and save NumPy arrays plus
  the fitted scaler object to ``data/processed``.
"""

from __future__ import annotations

import argparse
import logging
import logging.config
import os
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CONFIG_DIR = PROJECT_ROOT / "configs"


def configure_logging() -> None:
    """Configure logging from the YAML config file if available.

    Falls back to a basicConfig setup if the YAML file is missing.
    """

    config_path = CONFIG_DIR / "logging_config.yaml"
    if config_path.exists():
        import yaml

        with config_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        logging.config.dictConfig(cfg)  # type: ignore[arg-type]
    else:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] [%(levelname)s] %(name)s - %(message)s",
        )


logger = logging.getLogger("tcn_anomaly_detector.preprocess")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments with environment-variable defaults."""

    env = os.getenv

    parser = argparse.ArgumentParser(
        description="Download and preprocess the time-series dataset for the TCN autoencoder.",
    )
    parser.add_argument(
        "--dataset-name",
        default=env("DATASET_NAME", "NASA_SMAP"),
        help="Name of the dataset to download and preprocess.",
    )
    parser.add_argument(
        "--dataset-url",
        default=env("DATASET_URL", ""),
        help="Download URL for the dataset. If empty, the script expects files to already exist in data/raw.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=int(env("WINDOW_SIZE", "100")),
        help="Length of each sliding window (number of timesteps).",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=float(env("TRAIN_FRACTION", "0.7")),
        help="Fraction of windows to use for training (rest for testing).",
    )
    parser.add_argument(
        "--scaler",
        choices=["minmax", "standard"],
        default=env("SCALER_TYPE", "minmax"),
        help="Type of feature scaler to use.",
    )

    return parser.parse_args()


def download_dataset(output_dir: Path, dataset_name: str, url: str) -> Path:
    """Download the dataset into ``output_dir`` if a URL is provided.

    If ``url`` is empty, the function assumes that the dataset is already
    present in ``output_dir`` and returns the expected CSV or ZIP path.

    Returns
    -------
    Path
        Path to the downloaded (or existing) raw file.
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    if url:
        # Infer a filename from the URL, defaulting to ``<dataset_name>.csv``.
        filename = url.split("/")[-1] or f"{dataset_name}.csv"
        raw_path = output_dir / filename
        if raw_path.exists():
            logger.info("Raw dataset already exists at %s; skipping download.", raw_path)
            return raw_path

        logger.info("Downloading dataset '%s' from %s", dataset_name, url)

        try:
            import requests

            with requests.get(url, stream=True, timeout=120) as resp:  # type: ignore[attr-defined]
                resp.raise_for_status()
                with raw_path.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
        except Exception as exc:  # pragma: no cover - network / access issues
            logger.error("Failed to download dataset from %s: %s", url, exc)

            # Optional local fallback for environments that cannot reach the
            # official Telemanom S3 bucket. When the environment variable
            # ``USE_SYNTHETIC_FALLBACK`` is set to ``1``, generate a small
            # synthetic multivariate time series so that the rest of the
            # pipeline (scaling, windowing, training) can still be executed
            # for testing and development purposes.
            if os.getenv("USE_SYNTHETIC_FALLBACK", "0") == "1":
                logger.warning(
                    "USE_SYNTHETIC_FALLBACK=1 and download failed; "
                    "creating a synthetic dataset instead. This is intended "
                    "for local testing only and will not use the real NASA "
                    "SMAP/MSL data."
                )
                return generate_synthetic_dataset(output_dir, dataset_name)

            # In evaluation environments, we re-raise so failures are visible.
            raise

        logger.info("Finished downloading dataset to %s", raw_path)
        return raw_path

    # No URL provided: assume a CSV already exists.
    # Prefer <dataset_name>.csv if present; otherwise, optionally fall back
    # to a synthetic dataset when USE_SYNTHETIC_FALLBACK=1.
    csv_path = output_dir / f"{dataset_name}.csv"
    if csv_path.exists():
        logger.info("Using existing dataset at %s", csv_path)
        return csv_path

    if os.getenv("USE_SYNTHETIC_FALLBACK", "0") == "1":
        logger.warning(
            "No DATASET_URL provided and %s does not exist; "
            "USE_SYNTHETIC_FALLBACK=1 so a synthetic dataset will be created instead.",
            csv_path,
        )
        return generate_synthetic_dataset(output_dir, dataset_name)

    raise FileNotFoundError(
        f"No DATASET_URL provided and expected raw file {csv_path} does not exist. "
        "Place the dataset there or set DATASET_URL."
    )


def generate_synthetic_dataset(output_dir: Path, dataset_name: str) -> Path:
    """Generate a small synthetic multivariate time series CSV.

    This is used only as a fallback when the real dataset cannot be
    downloaded and ``USE_SYNTHETIC_FALLBACK=1`` is set in the
    environment. It allows the rest of the pipeline to be exercised
    locally without depending on external network access.
    """

    length = 4000
    num_features = 4

    rng = np.random.default_rng(42)
    t = np.arange(length, dtype=float)

    base = np.sin(2 * np.pi * t / 50.0) + 0.3 * np.sin(2 * np.pi * t / 100.0)
    data = []
    for i in range(num_features):
        noise = 0.1 * rng.standard_normal(size=length)
        data.append(base + 0.05 * i + noise)

    arr = np.stack(data, axis=1).astype("float32")
    timestamps = pd.date_range("2020-01-01", periods=length, freq="T")

    df = pd.DataFrame(arr, columns=[f"ch_{i}" for i in range(num_features)])
    df.insert(0, "timestamp", timestamps)

    csv_path = output_dir / f"{dataset_name}_synthetic.csv"
    df.to_csv(csv_path, index=False)

    logger.warning(
        "Synthetic dataset created at %s with shape %s; this is for local "
        "testing only and does not contain the real NASA SMAP/MSL data.",
        csv_path,
        df.shape,
    )

    return csv_path


def load_dataset(raw_path: Path) -> pd.DataFrame:
    """Load the raw dataset into a pandas DataFrame.

        The function supports two modes:

        * A telemanom ``data.zip`` archive as provided by the public
            NASA SMAP/MSL dataset. In this case the file contains ``data/``
            with ``train/`` and ``test/`` subdirectories, each holding one
            ``.npy`` file per channel. We load the first available channel
            from ``train`` and ``test`` and concatenate them along the time
            axis to form a multivariate series.
        * A generic CSV file (or simple ZIP archive containing a single
            CSV); in this case, the first column is treated as the index if
            it looks like a timestamp or integer index.
    """

    logger.info("Loading raw dataset from %s", raw_path)

    # Special handling for telemanom's data.zip payload.
    if raw_path.name == "data.zip":
        import zipfile

        extract_dir = raw_path.parent / "telemanom_data"
        if not extract_dir.exists():
            logger.info("Extracting telemanom data archive to %s", extract_dir)
            with zipfile.ZipFile(raw_path, "r") as zf:
                zf.extractall(extract_dir)

        train_dir = extract_dir / "data" / "train"
        test_dir = extract_dir / "data" / "test"
        if not train_dir.exists() or not test_dir.exists():
            raise FileNotFoundError(
                "Expected data/train and data/test directories inside telemanom data archive."
            )

        train_files = sorted(f for f in train_dir.glob("*.npy") if f.is_file())
        test_files = sorted(f for f in test_dir.glob("*.npy") if f.is_file())
        if not train_files or not test_files:
            raise FileNotFoundError("No .npy files found in telemanom train/test directories.")

        # Use the intersection of channel IDs present in both splits and
        # select one representative channel for this project.
        train_ids = {p.stem for p in train_files}
        test_ids = {p.stem for p in test_files}
        common_ids = sorted(train_ids & test_ids)
        if not common_ids:
            raise ValueError("No common channel IDs between train and test in telemanom data.")

        chan_id = common_ids[0]
        logger.info("Using telemanom channel '%s' as the base time series.", chan_id)

        train_arr = np.load(train_dir / f"{chan_id}.npy")
        test_arr = np.load(test_dir / f"{chan_id}.npy")

        # Telemanom data is already scaled to (-1, 1) and has shape
        # (timesteps, num_features). We simply concatenate train and test
        # along the time axis.
        full_arr = np.concatenate([train_arr, test_arr], axis=0)
        index = pd.RangeIndex(start=0, stop=full_arr.shape[0])
        df = pd.DataFrame(full_arr.astype("float32"), index=index)
    else:
        # Generic CSV/ZIP path.
        if raw_path.suffix == ".zip":
            df = pd.read_csv(raw_path, compression="zip")
        else:
            df = pd.read_csv(raw_path)

    if df.empty:
        raise ValueError("Loaded dataset is empty; check the raw file.")

    # If a column named 'timestamp' exists, use it as a DateTimeIndex.
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp")
    else:
        # Otherwise, use a simple integer index.
        df.index = pd.RangeIndex(start=0, stop=len(df))

    # Ensure all feature columns are floats.
    df = df.astype("float32")

    logger.info("Loaded dataset with shape %s (timesteps x features)", df.shape)
    return df


def make_scaler(kind: str) -> Tuple[object, str]:
    """Create a scaler instance based on the requested type."""

    if kind == "standard":
        return StandardScaler(), "standard"
    return MinMaxScaler(), "minmax"


def create_windows(data: np.ndarray, window_size: int) -> np.ndarray:
    """Convert a 2D time-series array into sliding windows.

    Parameters
    ----------
    data:
        Array of shape ``(T, num_features)``.
    window_size:
        Number of timesteps per window.

    Returns
    -------
    np.ndarray
        Array of shape ``(num_windows, num_features, window_size)``.
    """

    T, num_features = data.shape
    if T < window_size:
        raise ValueError(
            f"Time dimension T={T} is smaller than window_size={window_size}."
        )

    num_windows = T - window_size + 1
    windows = np.empty((num_windows, num_features, window_size), dtype=data.dtype)

    for i in range(num_windows):
        # Slice [i : i + window_size] along the time axis and transpose to
        # (num_features, window_size) for Conv1d input.
        window = data[i : i + window_size].T
        windows[i] = window

    return windows


def main() -> None:
    """Entry point for data download, normalization and windowing."""

    configure_logging()
    args = parse_args()

    logger.info("Starting preprocessing with args: %s", vars(args))

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw_path = download_dataset(RAW_DIR, args.dataset_name, args.dataset_url)
    df = load_dataset(raw_path)

    # Fit scaler on the training portion of the timeline, then transform all.
    T = len(df)
    split_index = int(T * args.train_fraction)
    train_slice = df.iloc[:split_index]

    scaler, scaler_name = make_scaler(args.scaler)
    logger.info(
        "Fitting %s scaler on %d training timesteps with %d features.",
        scaler_name,
        train_slice.shape[0],
        train_slice.shape[1],
    )

    scaler.fit(train_slice.values)
    scaled_all = scaler.transform(df.values)

    # Window the scaled data and then split by windows along time.
    windows = create_windows(scaled_all, args.window_size)
    num_windows = windows.shape[0]
    num_train_windows = int(num_windows * args.train_fraction)

    train_windows = windows[:num_train_windows]
    test_windows = windows[num_train_windows:]

    # Save outputs
    train_path = PROCESSED_DIR / "train.npy"
    test_path = PROCESSED_DIR / "test.npy"
    scaler_path = PROCESSED_DIR / "scaler.pkl"
    window_index_path = PROCESSED_DIR / "window_start_indices.npy"

    np.save(train_path, train_windows.astype("float32"))
    np.save(test_path, test_windows.astype("float32"))
    joblib.dump(scaler, scaler_path)

    # Optional: save window start indices to map back to original timeline.
    window_start_indices = np.arange(num_windows, dtype=np.int64)
    np.save(window_index_path, window_start_indices)

    logger.info("Saved training windows to %s", train_path)
    logger.info("Saved test windows to %s", test_path)
    logger.info("Saved scaler to %s", scaler_path)
    logger.info("Saved window start indices to %s", window_index_path)
    logger.info(
        "Preprocessing complete. Train windows: %s, Test windows: %s, "
        "window shape: (features=%d, window_size=%d)",
        train_windows.shape[0],
        test_windows.shape[0],
        train_windows.shape[1],
        train_windows.shape[2],
    )


if __name__ == "__main__":
    main()
