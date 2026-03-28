"""Evaluate the trained TCN autoencoder and generate anomaly artifacts.

Core responsibilities (requirement 5):

* Load preprocessed windows and the trained model.
* Compute reconstruction errors and aggregate them to a per-timestep
  anomaly score.
* Smooth the raw error signal.
* Apply percentile- and POT-based thresholding.
* Persist scores and detected anomalies to CSV files under
  ``results/``.

The script is agnostic to whether the underlying data came from the
real Telemanom NASA SMAP/MSL dataset or from the synthetic fallback
used during preprocessing; it only depends on the processed NumPy
arrays and trained model checkpoint.
"""

from __future__ import annotations

import argparse
import logging
import logging.config
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from scipy.stats import genpareto

# Support both running as a top-level script (python scripts/evaluate.py)
# and importing as part of the "scripts" package (pytest, other modules).
try:  # pragma: no cover - import shim
    from scripts.train import TCNAutoencoder
except ModuleNotFoundError:  # pragma: no cover - script execution path
    from train import TCNAutoencoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_DIR = PROJECT_ROOT / "configs"


def configure_logging() -> None:
    """Configure logging from the YAML config file if available.

    Falls back to basicConfig if the logging configuration file is
    missing. This mirrors the behaviour of the other project scripts
    so evaluation logs integrate with the same setup.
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


logger = logging.getLogger("tcn_anomaly_detector.evaluate")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments with environment-backed defaults."""

    env = os.getenv
    parser = argparse.ArgumentParser(
        description="Evaluate the TCN autoencoder and compute anomaly scores.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=int(env("WINDOW_SIZE", "100")),
        help="Window size used during preprocessing (for sanity checks).",
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=int(env("LATENT_DIM", "64")),
        help="Latent channel dimension used in the trained model.",
    )
    parser.add_argument(
        "--tcn-layers",
        type=int,
        default=int(env("TCN_LAYERS", "4")),
        help="Number of TCN layers in encoder/decoder.",
    )
    parser.add_argument(
        "--tcn-kernel-size",
        type=int,
        default=int(env("TCN_KERNEL_SIZE", "3")),
        help="Kernel size for causal convolutions.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=float(env("DROPOUT", "0.1")),
        help="Dropout rate inside TCN blocks.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(env("EVAL_BATCH_SIZE", env("BATCH_SIZE", "64"))),
        help="Batch size to use during evaluation.",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=float(env("TRAIN_FRACTION", "0.7")),
        help=(
            "Fraction of timesteps considered 'training'/normal. "
            "Must match the value used in preprocessing."
        ),
    )
    parser.add_argument(
        "--smoothing-alpha",
        type=float,
        default=float(env("SMOOTHING_ALPHA", "0.1")),
        help="Smoothing factor for the EMA of reconstruction errors.",
    )
    parser.add_argument(
        "--percentile-quantile",
        type=float,
        default=float(env("PERCENTILE_QUANTILE", "0.99")),
        help="Quantile for percentile-based thresholding.",
    )
    parser.add_argument(
        "--pot-initial-quantile",
        type=float,
        default=float(env("POT_INITIAL_QUANTILE", "0.95")),
        help="Initial quantile to define the POT threshold base level.",
    )
    parser.add_argument(
        "--pot-target-prob",
        type=float,
        default=float(env("POT_TARGET_PROB", "0.99")),
        help="Target exceedance probability for POT threshold.",
    )

    return parser.parse_args()


def load_windows() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load training/test windows and window start indices.

    Returns
    -------
    (train_windows, test_windows, window_start_indices)
    """

    train_path = DATA_DIR / "train.npy"
    test_path = DATA_DIR / "test.npy"
    index_path = DATA_DIR / "window_start_indices.npy"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Processed train/test windows not found. Run scripts/preprocess_data.py first."
        )
    if not index_path.exists():
        raise FileNotFoundError(
            "Window start indices not found. Ensure preprocessing completed successfully."
        )

    train_windows = np.load(train_path)
    test_windows = np.load(test_path)
    window_start_indices = np.load(index_path)

    if train_windows.ndim != 3 or test_windows.ndim != 3:
        raise ValueError(
            "Expected train/test windows with 3 dimensions (N, C, T); "
            f"got train={train_windows.shape}, test={test_windows.shape}."
        )

    logger.info(
        "Loaded train windows %s and test windows %s",
        train_windows.shape,
        test_windows.shape,
    )

    return train_windows.astype("float32"), test_windows.astype("float32"), window_start_indices


def build_model(
    num_channels: int,
    args: argparse.Namespace,
) -> torch.nn.Module:
    """Recreate the TCN autoencoder architecture and load weights."""

    model_path = MODELS_DIR / "tcn_autoencoder.pth"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {model_path}. Run scripts/train.py first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device for evaluation: %s", device)

    model = TCNAutoencoder(
        in_channels=num_channels,
        latent_channels=args.latent_dim,
        num_layers=args.tcn_layers,
        kernel_size=args.tcn_kernel_size,
        dropout=args.dropout,
    ).to(device)

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    return model


def compute_window_errors(
    windows: np.ndarray,
    model: torch.nn.Module,
    batch_size: int,
) -> np.ndarray:
    """Compute per-window, per-timestep reconstruction errors.

    Parameters
    ----------
    windows:
        Array of shape ``(N, C, T)``.
    model:
        Trained TCN autoencoder.
    batch_size:
        Batch size to use during inference.

    Returns
    -------
    np.ndarray
        Array of shape ``(N, T)`` with mean-squared error per timestep
        (averaged over channels) for each window.
    """

    device = next(model.parameters()).device
    num_windows, _, window_size = windows.shape
    errors = np.empty((num_windows, window_size), dtype="float32")

    model.eval()
    idx = 0
    with torch.no_grad():
        while idx < num_windows:
            batch_np = windows[idx : idx + batch_size]
            batch = torch.from_numpy(batch_np).to(device)
            recon = model(batch)
            mse = torch.mean((recon - batch) ** 2, dim=1)  # (B, T)
            errors[idx : idx + batch_np.shape[0]] = mse.cpu().numpy()
            idx += batch_np.shape[0]

    return errors


def window_errors_to_timestep_errors(
    window_errors: np.ndarray,
    window_start_indices: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """Aggregate window-level errors to a per-timestep signal.

    For each original time index ``t``, we average the errors from all
    windows that include that timestep.
    """

    num_windows = window_errors.shape[0]
    if window_start_indices.shape[0] != num_windows:
        raise ValueError(
            "Mismatch between number of windows and window_start_indices: "
            f"windows={num_windows}, indices={window_start_indices.shape[0]}."
        )

    # When windows are created with stride 1 starting at 0, the total
    # number of timesteps T satisfies: num_windows = T - window_size + 1.
    T = int(num_windows + window_size - 1)

    sum_errors = np.zeros(T, dtype="float32")
    counts = np.zeros(T, dtype="int32")

    for w in range(num_windows):
        start = int(window_start_indices[w])
        for offset in range(window_size):
            t = start + offset
            if 0 <= t < T:
                sum_errors[t] += window_errors[w, offset]
                counts[t] += 1

    # Avoid division by zero; timesteps without any contributing windows
    # are left at zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_errors = np.divide(
            sum_errors,
            counts,
            out=np.zeros_like(sum_errors),
            where=counts > 0,
        )

    return raw_errors


def smooth_errors(raw_errors: np.ndarray, alpha: float) -> np.ndarray:
    """Exponentially smooth the raw error signal using EMA.

    ema_t = alpha * raw_t + (1 - alpha) * ema_{t-1}.
    """

    if raw_errors.size == 0:
        return raw_errors

    smoothed = np.empty_like(raw_errors, dtype="float32")
    smoothed[0] = raw_errors[0]
    for t in range(1, raw_errors.size):
        smoothed[t] = alpha * raw_errors[t] + (1.0 - alpha) * smoothed[t - 1]

    return smoothed


def percentile_threshold(train_smoothed: np.ndarray, q: float) -> float:
    """Compute a percentile-based anomaly threshold."""

    if train_smoothed.size == 0:
        raise ValueError("Training smoothed error array is empty.")
    return float(np.quantile(train_smoothed, q))


def pot_threshold(
    train_smoothed: np.ndarray,
    initial_quantile: float,
    target_prob: float,
) -> float:
    """Compute a POT-based anomaly threshold using a GPD fit."""

    if train_smoothed.size == 0:
        raise ValueError("Training smoothed error array is empty.")

    u = float(np.quantile(train_smoothed, initial_quantile))
    excesses = train_smoothed[train_smoothed > u] - u
    if excesses.size < 10:
        logger.warning(
            "Not enough exceedances (%d) above initial quantile %.3f for POT; "
            "falling back to percentile thresholding.",
            excesses.size,
            initial_quantile,
        )
        return float(np.quantile(train_smoothed, target_prob))

    # Fit Generalized Pareto Distribution to the excesses with loc fixed at 0.
    shape, loc, scale = genpareto.fit(excesses, floc=0.0)
    logger.info(
        "Fitted GPD parameters for POT: shape=%.4f, loc=%.4f, scale=%.4f",
        shape,
        loc,
        scale,
    )

    # Compute the threshold for the target exceedance probability.
    pot_excess = genpareto.ppf(target_prob, shape, loc=0.0, scale=scale)
    threshold = float(u + pot_excess)
    return threshold


def save_anomaly_scores(
    indices: np.ndarray,
    raw_errors: np.ndarray,
    smoothed_errors: np.ndarray,
) -> Path:
    """Save per-timestep anomaly scores to CSV."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "anomaly_scores.csv"

    if not (
        indices.shape[0] == raw_errors.shape[0] == smoothed_errors.shape[0]
    ):
        raise ValueError("Indices, raw_errors, and smoothed_errors must have the same length.")

    with path.open("w", encoding="utf-8") as f:
        f.write("index,raw_error,smoothed_error\n")
        for idx, r, s in zip(indices, raw_errors, smoothed_errors):
            f.write(f"{int(idx)},{float(r)},{float(s)}\n")

    logger.info("Saved anomaly scores to %s", path)
    return path


def save_anomalies(
    indices: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    filename: str,
) -> Path:
    """Save detected anomalies (indices exceeding threshold) to CSV."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename

    mask = scores > threshold
    with path.open("w", encoding="utf-8") as f:
        f.write("index,anomaly_score\n")
        for idx, score in zip(indices[mask], scores[mask]):
            f.write(f"{int(idx)},{float(score)}\n")

    logger.info(
        "Saved %d anomalies to %s with threshold %.6f",
        int(mask.sum()),
        path,
        threshold,
    )
    return path


def main() -> None:
    """Entry point for inference and anomaly scoring (Phase 5)."""

    configure_logging()
    args = parse_args()

    logger.info("Starting evaluation with args: %s", vars(args))

    train_windows, test_windows, window_start_indices = load_windows()
    num_train = train_windows.shape[0]
    num_test = test_windows.shape[0]
    num_channels = train_windows.shape[1]
    window_size = train_windows.shape[2]

    if window_size != args.window_size:
        logger.warning(
            "Window size from data (%d) does not match CLI/env value (%d).",
            window_size,
            args.window_size,
        )

    # Concatenate train and test windows so that window_start_indices,
    # which were saved for all windows, still line up.
    all_windows = np.concatenate([train_windows, test_windows], axis=0)
    num_windows = all_windows.shape[0]

    if window_start_indices.shape[0] != num_windows:
        raise ValueError(
            "window_start_indices length does not match total windows: "
            f"indices={window_start_indices.shape[0]}, windows={num_windows}."
        )

    model = build_model(num_channels=num_channels, args=args)

    logger.info("Computing per-window reconstruction errors for %d windows", num_windows)
    window_errors = compute_window_errors(all_windows, model, batch_size=args.batch_size)

    raw_errors = window_errors_to_timestep_errors(
        window_errors=window_errors,
        window_start_indices=window_start_indices,
        window_size=window_size,
    )
    indices = np.arange(raw_errors.shape[0], dtype=np.int64)

    smoothed_errors = smooth_errors(raw_errors, alpha=args.smoothing_alpha)

    # Determine which timesteps are considered "training" for threshold
    # estimation. This mirrors the fraction used during preprocessing.
    T = raw_errors.shape[0]
    train_T = int(T * args.train_fraction)
    train_smoothed = smoothed_errors[:train_T]

    pct_threshold = percentile_threshold(train_smoothed, args.percentile_quantile)
    pot_thr = pot_threshold(
        train_smoothed,
        initial_quantile=args.pot_initial_quantile,
        target_prob=args.pot_target_prob,
    )

    save_anomaly_scores(indices, raw_errors, smoothed_errors)
    save_anomalies(indices, smoothed_errors, pct_threshold, "anomalies_percentile.csv")
    save_anomalies(indices, smoothed_errors, pot_thr, "anomalies_pot.csv")

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
