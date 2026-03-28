"""Tests for scripts.train.

These tests run the training loop on a small synthetic dataset produced
by the preprocessing script and verify that the model can perform a
forward pass and that training for a single epoch writes a checkpoint.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scripts import preprocess_data, train


def _run_preprocess_into(tmp_path: Path) -> None:
    """Helper to run preprocessing into a temporary directory."""

    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"

    # Use synthetic fallback to avoid network access.
    preprocess_data.DATA_DIR = data_dir
    preprocess_data.RAW_DIR = raw_dir
    preprocess_data.PROCESSED_DIR = processed_dir

    preprocess_data.main()


def test_model_forward_pass(tmp_path: Path, monkeypatch) -> None:
    """TCNAutoencoder forward pass preserves input shape (N, C, T)."""

    _run_preprocess_into(tmp_path)

    processed_dir = tmp_path / "data" / "processed"
    train_windows = np.load(processed_dir / "train.npy")
    num_windows, num_channels, window_size = train_windows.shape

    # Monkeypatch train.DATA_DIR to look in the temporary processed dir.
    train.DATA_DIR = processed_dir

    args = train.parse_args()
    # Ensure window-size arg matches the data to avoid spurious warnings.
    args.window_size = window_size

    windows = train.load_training_data()
    model = train.TCNAutoencoder(
        in_channels=num_channels,
        latent_channels=args.latent_dim,
        num_layers=args.tcn_layers,
        kernel_size=args.tcn_kernel_size,
        dropout=args.dropout,
    )

    # Convert NumPy windows to a Torch tensor for the forward pass.
    batch = torch.from_numpy(windows[:4].astype("float32"))
    out = model(batch)

    assert out.shape == batch.shape


def test_train_single_epoch_writes_model(tmp_path: Path, monkeypatch) -> None:
    """Training for a single epoch should write a model checkpoint."""

    _run_preprocess_into(tmp_path)

    processed_dir = tmp_path / "data" / "processed"
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"

    train.DATA_DIR = processed_dir
    train.MODELS_DIR = models_dir
    train.RESULTS_DIR = results_dir

    args = train.parse_args()
    args.num_epochs = 1

    train.train_model(args)

    model_path = models_dir / "tcn_autoencoder.pth"
    assert model_path.exists()
