"""Utility helpers for the TCN anomaly detector Streamlit app.

This module centralises data/model loading and simple transformations
used across the Streamlit dashboard. All helpers are designed to work
regardless of whether the underlying data came from the real Telemanom
NASA SMAP/MSL dataset or from the synthetic fallback generated during
preprocessing – they operate purely on the processed NumPy arrays and
artifacts produced by earlier phases.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Mapping, Tuple

import numpy as np
import pandas as pd
import torch
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Ensure the project root (which contains the "scripts" package) is on
# sys.path so that imports work when running "streamlit run app/main.py"
# from the project root or when the working directory is the app folder.
if str(PROJECT_ROOT) not in sys.path:  # pragma: no cover - environment shim
    sys.path.append(str(PROJECT_ROOT))

# Import the TCNAutoencoder definition used for reconstructions. Support
# both importing the "scripts" package and running in environments where
# only modules are directly importable.
try:  # pragma: no cover - import shim
    from scripts.train import TCNAutoencoder
except ModuleNotFoundError:  # pragma: no cover - fallback when "scripts" is not a package
    from train import TCNAutoencoder
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"


def ensure_directories() -> None:
    """Create key runtime directories if they do not exist."""

    for path in (DATA_DIR, PROCESSED_DIR, RESULTS_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)


@st.cache_data(show_spinner=False)
def load_window_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load training/test windows and window start indices.

    Returns
    -------
    (train_windows, test_windows, window_start_indices)
    """

    train_path = PROCESSED_DIR / "train.npy"
    test_path = PROCESSED_DIR / "test.npy"
    index_path = PROCESSED_DIR / "window_start_indices.npy"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Processed train/test windows not found. Run scripts/preprocess_data.py first."
        )
    if not index_path.exists():
        raise FileNotFoundError(
            "Window start indices not found. Ensure preprocessing completed successfully."
        )

    train_windows = np.load(train_path).astype("float32")
    test_windows = np.load(test_path).astype("float32")
    window_start_indices = np.load(index_path).astype("int64")

    if train_windows.ndim != 3 or test_windows.ndim != 3:
        raise ValueError(
            "Expected train/test windows with 3 dimensions (N, C, T); "
            f"got train={train_windows.shape}, test={test_windows.shape}."
        )

    return train_windows, test_windows, window_start_indices


def aggregate_windows_to_series(
    windows: np.ndarray,
    window_start_indices: np.ndarray,
) -> np.ndarray:
    """Reconstruct a per-timestep multivariate series from windows.

    This mirrors the aggregation strategy used for reconstruction
    errors: for each timestep we average the values from all windows
    that cover that timestep.
    """

    num_windows, num_channels, window_size = windows.shape
    if window_start_indices.shape[0] != num_windows:
        raise ValueError(
            "window_start_indices length does not match number of windows: "
            f"indices={window_start_indices.shape[0]}, windows={num_windows}."
        )

    T = int(num_windows + window_size - 1)
    sum_vals = np.zeros((T, num_channels), dtype="float32")
    counts = np.zeros((T, num_channels), dtype="int32")

    for w in range(num_windows):
        start = int(window_start_indices[w])
        for offset in range(window_size):
            t = start + offset
            if 0 <= t < T:
                sum_vals[t] += windows[w, :, offset]
                counts[t] += 1

    with np.errstate(divide="ignore", invalid="ignore"):
        series = np.divide(
            sum_vals,
            counts,
            out=np.zeros_like(sum_vals),
            where=counts > 0,
        )

    return series


@st.cache_data(show_spinner=False)
def load_anomaly_scores() -> pd.DataFrame:
    """Load per-timestep anomaly scores from results/anomaly_scores.csv."""

    path = RESULTS_DIR / "anomaly_scores.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Anomaly scores CSV not found at {path}. Run scripts/evaluate.py first."
        )

    df = pd.read_csv(path)
    # Ensure the main index column is named 'index' and is integer.
    if "index" not in df.columns:
        raise ValueError("anomaly_scores.csv must contain an 'index' column.")
    df["index"] = df["index"].astype("int64")
    return df


@st.cache_data(show_spinner=False)
def load_anomalies_percentile() -> pd.DataFrame:
    """Load anomalies detected via percentile thresholding."""

    path = RESULTS_DIR / "anomalies_percentile.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Percentile anomalies CSV not found at {path}. Run scripts/evaluate.py first."
        )

    df = pd.read_csv(path)
    if "index" in df.columns:
        df["index"] = df["index"].astype("int64")
    return df


@st.cache_data(show_spinner=False)
def load_anomalies_pot() -> pd.DataFrame:
    """Load anomalies detected via POT thresholding."""

    path = RESULTS_DIR / "anomalies_pot.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"POT anomalies CSV not found at {path}. Run scripts/evaluate.py first."
        )

    df = pd.read_csv(path)
    if "index" in df.columns:
        df["index"] = df["index"].astype("int64")
    return df


def smooth_errors(raw_errors: np.ndarray, alpha: float) -> np.ndarray:
    """Exponentially smooth the raw error signal using EMA."""

    if raw_errors.size == 0:
        return raw_errors

    smoothed = np.empty_like(raw_errors, dtype="float32")
    smoothed[0] = raw_errors[0]
    for t in range(1, raw_errors.size):
        smoothed[t] = alpha * raw_errors[t] + (1.0 - alpha) * smoothed[t - 1]

    return smoothed


def load_model(num_channels: int) -> Tuple[torch.nn.Module, torch.device]:
    """Recreate the trained TCN autoencoder and load its weights."""

    model_path = MODELS_DIR / "tcn_autoencoder.pth"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {model_path}. Run scripts/train.py first."
        )

    env = os.getenv
    latent_dim = int(env("LATENT_DIM", "64"))
    num_layers = int(env("TCN_LAYERS", "4"))
    kernel_size = int(env("TCN_KERNEL_SIZE", "3"))
    dropout = float(env("DROPOUT", "0.1"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TCNAutoencoder(
        in_channels=num_channels,
        latent_channels=latent_dim,
        num_layers=num_layers,
        kernel_size=kernel_size,
        dropout=dropout,
    ).to(device)

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    return model, device


def compute_channel_contributions(
    model: torch.nn.Module,
    device: torch.device,
    window: np.ndarray,
    channel_names: Mapping[int, str],
) -> Dict[str, float]:
    """Compute per-channel reconstruction error for a single window.

    Parameters
    ----------
    model:
        Trained TCN autoencoder.
    device:
        Device on which the model resides.
    window:
        Array of shape ``(C, T)`` representing one window.
    channel_names:
        Mapping from channel index to channel name.
    """

    if window.ndim != 2:
        raise ValueError(f"Expected window with shape (C, T), got {window.shape}.")

    with torch.no_grad():
        tensor = torch.from_numpy(window[None].astype("float32")).to(device)
        recon = model(tensor)
        # Mean squared error per channel, aggregated over time.
        per_channel = torch.mean((recon - tensor) ** 2, dim=2)[0].cpu().numpy()

    contributions: Dict[str, float] = {}
    for idx, val in enumerate(per_channel):
        name = channel_names.get(idx, f"ch_{idx}")
        contributions[name] = float(val)

    return contributions
