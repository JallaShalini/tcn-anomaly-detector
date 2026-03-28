"""Tests for scripts.preprocess_data.

These tests exercise the preprocessing pipeline on a small synthetic
dataset so they do not depend on downloading the real Telemanom
archive. They check that the expected processed files are created and
that shapes are sensible.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from scripts import preprocess_data


def test_preprocess_creates_expected_files(tmp_path: Path, monkeypatch) -> None:
    """Running main() should create processed arrays and scaler files."""

    # Point the script at a temporary data directory and enable the
    # synthetic fallback so no real download is required.
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"

    monkeypatch.setenv("DATASET_NAME", "TEST_SYNTH")
    monkeypatch.setenv("DATASET_URL", "https://invalid.example.com/data.zip")
    monkeypatch.setenv("USE_SYNTHETIC_FALLBACK", "1")

    # Monkeypatch module-level paths to point into the temp directory.
    preprocess_data.DATA_DIR = data_dir
    preprocess_data.RAW_DIR = raw_dir
    preprocess_data.PROCESSED_DIR = processed_dir

    preprocess_data.main()

    train_path = processed_dir / "train.npy"
    test_path = processed_dir / "test.npy"
    scaler_path = processed_dir / "scaler.pkl"
    index_path = processed_dir / "window_start_indices.npy"

    assert train_path.exists()
    assert test_path.exists()
    assert scaler_path.exists()
    assert index_path.exists()


def test_preprocess_window_shapes(tmp_path: Path, monkeypatch) -> None:
    """Processed windows should have shape (N, C, T) with T=WINDOW_SIZE."""

    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"

    monkeypatch.setenv("DATASET_NAME", "TEST_SYNTH_SHAPES")
    monkeypatch.setenv("DATASET_URL", "https://invalid.example.com/data.zip")
    monkeypatch.setenv("USE_SYNTHETIC_FALLBACK", "1")
    monkeypatch.setenv("WINDOW_SIZE", "50")

    preprocess_data.DATA_DIR = data_dir
    preprocess_data.RAW_DIR = raw_dir
    preprocess_data.PROCESSED_DIR = processed_dir

    preprocess_data.main()

    train = np.load(processed_dir / "train.npy")
    test = np.load(processed_dir / "test.npy")

    assert train.ndim == 3
    assert test.ndim == 3
    # (N, C, T) where T equals WINDOW_SIZE.
    assert train.shape[2] == 50
    assert test.shape[2] == 50
