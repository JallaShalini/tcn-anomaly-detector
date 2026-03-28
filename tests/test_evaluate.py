"""Tests for scripts.evaluate.

These tests run the full evaluation pipeline on synthetic data (via the
existing preprocessing and training scripts) and verify that the
expected CSV outputs are produced with the correct headers.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts import evaluate, preprocess_data, train


def _prepare_pipeline(tmp_path: Path) -> None:
    """Run preprocessing and training into a temporary workspace."""

    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"

    # Configure module-level paths and synthetic fallback.
    preprocess_data.DATA_DIR = data_dir
    preprocess_data.RAW_DIR = raw_dir
    preprocess_data.PROCESSED_DIR = processed_dir

    train.DATA_DIR = processed_dir
    train.MODELS_DIR = models_dir
    train.RESULTS_DIR = results_dir

    evaluate.DATA_DIR = processed_dir
    evaluate.MODELS_DIR = models_dir
    evaluate.RESULTS_DIR = results_dir

    # Run preprocessing and a short training run.
    preprocess_data.main()
    args = train.parse_args()
    args.num_epochs = 1
    train.train_model(args)


def test_evaluate_creates_csv_outputs(tmp_path: Path, monkeypatch) -> None:
    """Evaluation should produce the three required CSV artifacts."""

    # Ensure synthetic fallback is enabled so no real download occurs.
    monkeypatch.setenv("USE_SYNTHETIC_FALLBACK", "1")

    _prepare_pipeline(tmp_path)

    results_dir = tmp_path / "results"

    evaluate.RESULTS_DIR = results_dir
    evaluate.main()

    scores_path = results_dir / "anomaly_scores.csv"
    pct_path = results_dir / "anomalies_percentile.csv"
    pot_path = results_dir / "anomalies_pot.csv"

    assert scores_path.exists()
    assert pct_path.exists()
    assert pot_path.exists()

    scores_df = pd.read_csv(scores_path)
    assert list(scores_df.columns) == ["index", "raw_error", "smoothed_error"]

    pct_df = pd.read_csv(pct_path)
    assert list(pct_df.columns) == ["index", "anomaly_score"]

    pot_df = pd.read_csv(pot_path)
    assert list(pot_df.columns) == ["index", "anomaly_score"]
