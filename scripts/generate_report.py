"""Headless report generator for the TCN anomaly detector.

This script mirrors the core data loading performed by the Streamlit
app and invokes ``app.main.generate_full_report`` to create a compact
JSON report under ``results/streamlit_report.json``. It is intended for
CI/QA and Docker-based environments where clicking the Streamlit
"Generate Full Report" button is not practical.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # pragma: no cover - import shim
    sys.path.append(str(PROJECT_ROOT))

from app.main import generate_full_report
from app.utils import (
    RESULTS_DIR,
    aggregate_windows_to_series,
    ensure_directories,
    load_anomaly_scores,
    load_window_data,
    smooth_errors,
)


def main() -> Path:
    """Generate the JSON report and return its path.

    The report contains the same top-level keys used by the Streamlit
    app:

    - ``signalData``
    - ``reconstructionData`` (currently ``null``)
    - ``anomalyScores``
    - ``channelContributions`` (empty by default)
    """

    ensure_directories()

    # Load processed windows and aggregate back to a multivariate
    # time-series, matching the logic used in the dashboard.
    train_windows, test_windows, window_start_indices = load_window_data()
    all_windows = np.concatenate([train_windows, test_windows], axis=0)

    num_channels = all_windows.shape[1]
    series_arr = aggregate_windows_to_series(all_windows, window_start_indices)
    channel_names = [f"ch_{i}" for i in range(num_channels)]
    signal_df = pd.DataFrame(series_arr, columns=channel_names)

    # Load anomaly scores and recompute the smoothed error curve using
    # the default EMA alpha used in the app sidebar.
    scores_df = load_anomaly_scores()
    raw_errors = scores_df["raw_error"].to_numpy(dtype="float32")
    ema_alpha = 0.1
    display_smoothed_arr = smooth_errors(raw_errors, alpha=ema_alpha)
    display_smoothed = pd.Series(
        display_smoothed_arr,
        index=scores_df["index"],
        name="smoothed_error",
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = generate_full_report(
        signal_df=signal_df,
        display_smoothed=display_smoothed,
        percentile_anoms=None,
        channel_contributions=None,
    )

    return report_path


if __name__ == "__main__":  # pragma: no cover - simple CLI wrapper
    path = main()
    print(f"Full report written to {path}")
