"""Streamlit dashboard for the TCN anomaly detector (phases 6, 8, 9).

The app visualises the processed time-series, reconstruction-based
anomaly scores, and per-channel contributions. It also exposes a
"Generate Full Report" button that writes a compact JSON summary to
``results/streamlit_report.json`` for programmatic verification.

The dashboard operates on the processed artifacts produced by the
pipeline (preprocessing, training, evaluation) and therefore works the
same whether the underlying data came from the real Telemanom NASA
SMAP/MSL dataset or from the synthetic fallback.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

# Support running via "streamlit run app/main.py" (where the project root
# may or may not be on sys.path) as well as importing the app package.
try:  # pragma: no cover - import shim
    from app.components.anomaly_plot import render_anomaly_plot
    from app.components.contribution_chart import render_contribution_chart
    from app.components.signal_plot import render_signal_plot
    from app.utils import (
        RESULTS_DIR,
        aggregate_windows_to_series,
        compute_channel_contributions,
        ensure_directories,
        load_anomalies_percentile,
        load_anomalies_pot,
        load_anomaly_scores,
        load_model,
        load_window_data,
        smooth_errors,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    from components.anomaly_plot import render_anomaly_plot
    from components.contribution_chart import render_contribution_chart
    from components.signal_plot import render_signal_plot
    from utils import (
        RESULTS_DIR,
        aggregate_windows_to_series,
        compute_channel_contributions,
        ensure_directories,
        load_anomalies_percentile,
        load_anomalies_pot,
        load_anomaly_scores,
        load_model,
        load_window_data,
        smooth_errors,
    )


def generate_full_report(
    signal_df: pd.DataFrame,
    display_smoothed: pd.Series,
    percentile_anoms: pd.DataFrame | None,
    channel_contributions: dict[str, float] | None,
) -> Path:
    """Create a compact JSON report under results/streamlit_report.json."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "streamlit_report.json"

    # Take a small slice of the signal for the report to keep the file
    # reasonably small.
    sample_len = min(500, signal_df.shape[0])
    sample_indices = signal_df.index[:sample_len].tolist()

    signal_data = {
        "indices": sample_indices,
        "channels": {col: signal_df[col].iloc[:sample_len].tolist() for col in signal_df.columns},
    }

    reconstruction_data = None  # Optional: could be added later if full reconstructions are saved.

    anomaly_scores = [
        {"index": int(idx), "score": float(score)}
        for idx, score in zip(display_smoothed.index.tolist(), display_smoothed.to_numpy())
    ]

    # Choose contributions for one pre-selected event (first available
    # anomaly, if any were provided); otherwise fall back to the
    # supplied contributions mapping.
    contributions = channel_contributions or {}

    report = {
        "signalData": signal_data,
        "reconstructionData": reconstruction_data,
        "anomalyScores": anomaly_scores,
        "channelContributions": contributions,
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f)

    return path


def main() -> None:
    st.set_page_config(page_title="TCN Anomaly Detector", layout="wide")
    ensure_directories()

    st.title("TCN Autoencoder Time-Series Anomaly Detector")
    st.write(
        "Interactive dashboard for exploring the preprocessed time series, "
        "reconstructions, and anomaly scores produced by the TCN autoencoder."
    )

    # Sidebar controls
    st.sidebar.header("Configuration")
    st.sidebar.selectbox("Dataset", ["NASA SMAP / MSL (Telemanom)"])

    ema_alpha = st.sidebar.slider("EMA alpha", 0.01, 0.5, 0.1, step=0.01)
    pct_q = st.sidebar.slider("Percentile threshold q", 0.80, 0.999, 0.99)

    # Load core artifacts
    try:
        train_windows, test_windows, window_start_indices = load_window_data()
        all_windows = np.concatenate([train_windows, test_windows], axis=0)
    except Exception as exc:  # pragma: no cover - runtime guard
        st.error(f"Failed to load processed windows: {exc}")
        return

    num_channels = all_windows.shape[1]
    window_size = all_windows.shape[2]
    channel_names = {i: f"ch_{i}" for i in range(num_channels)}

    series_arr = aggregate_windows_to_series(all_windows, window_start_indices)
    signal_df = pd.DataFrame(series_arr, columns=[channel_names[i] for i in range(num_channels)])

    # Load anomaly scores and recompute smoothed curve with user-selected alpha.
    try:
        scores_df = load_anomaly_scores()
    except Exception as exc:  # pragma: no cover - runtime guard
        st.error(f"Failed to load anomaly scores: {exc}")
        return

    raw_errors = scores_df["raw_error"].to_numpy(dtype="float32")
    display_smoothed_arr = smooth_errors(raw_errors, alpha=ema_alpha)
    display_smoothed = pd.Series(display_smoothed_arr, index=scores_df["index"], name="smoothed_error")

    # Percentile-based threshold for display, derived from training portion.
    T = display_smoothed.shape[0]
    train_fraction = 0.7  # Must match the default used during preprocessing/evaluation.
    train_T = int(T * train_fraction)
    train_smoothed = display_smoothed.iloc[:train_T]
    pct_threshold = float(np.quantile(train_smoothed.to_numpy(), pct_q))

    # Attempt to load precomputed anomalies (for information / selection).
    pct_anoms_df = None
    pot_anoms_df = None
    try:
        pct_anoms_df = load_anomalies_percentile()
    except Exception:
        pass
    try:
        pot_anoms_df = load_anomalies_pot()
    except Exception:
        pass

    # Layout: tabs for different exploration views.
    tabs = st.tabs([
        "Signal Explorer",
        "Reconstruction Overlay",
        "Anomaly Scores",
        "Channel Contributions",
    ])

    # --- Signal Explorer ---
    with tabs[0]:
        st.subheader("Signal Explorer")
        available_channels = list(signal_df.columns)
        selected_channels = st.multiselect(
            "Channels", options=available_channels, default=available_channels[: min(3, len(available_channels))]
        )
        render_signal_plot(signal_df, selected_channels)

    # --- Reconstruction Overlay ---
    with tabs[1]:
        st.subheader("Reconstruction Overlay")
        st.write(
            "Reconstructions are derived from the trained TCN autoencoder "
            "using the same processed windows as the anomaly detector."
        )

        try:
            model, device = load_model(num_channels=num_channels)
        except Exception as exc:  # pragma: no cover - runtime guard
            st.warning(f"Unable to load model for reconstructions: {exc}")
            st.stop()

        channel = st.selectbox("Channel", list(signal_df.columns))

        # For simplicity, reconstruct a subset of windows and aggregate
        # them back to a per-timestep series for display.
        max_windows_for_recon = min(500, all_windows.shape[0])
        subset_windows = all_windows[:max_windows_for_recon]
        subset_indices = window_start_indices[:max_windows_for_recon]

        with torch.no_grad():
            tensor = torch.from_numpy(subset_windows.astype("float32")).to(device)
            recon = model(tensor).cpu().numpy()

        recon_series_arr = aggregate_windows_to_series(recon, subset_indices)
        recon_df = pd.DataFrame(recon_series_arr, columns=signal_df.columns)

        overlay_len = min(signal_df.shape[0], recon_df.shape[0])
        overlay_index = signal_df.index[:overlay_len]

        overlay = pd.DataFrame(
            {
                "original": signal_df[channel].iloc[:overlay_len].to_numpy(),
                "reconstruction": recon_df[channel].iloc[:overlay_len].to_numpy(),
            },
            index=overlay_index,
        )

        st.line_chart(overlay)

    # --- Anomaly Scores ---
    with tabs[2]:
        st.subheader("Anomaly Scores")
        st.write("Smoothed reconstruction error over time with adjustable percentile threshold.")

        scores_for_plot = pd.Series(display_smoothed.values, index=display_smoothed.index, name="score")
        render_anomaly_plot(scores_for_plot, threshold=pct_threshold)

        st.caption(
            f"Displayed threshold is the {pct_q:.3f} quantile of the training-region smoothed errors."
        )

        if pct_anoms_df is not None:
            st.markdown("**Top percentile-based anomalies (first 20):**")
            st.dataframe(pct_anoms_df.head(20))

        if pot_anoms_df is not None:
            st.markdown("**Top POT-based anomalies (first 20):**")
            st.dataframe(pot_anoms_df.head(20))

    # --- Channel Contributions ---
    with tabs[3]:
        st.subheader("Channel Contributions")

        # Select an anomaly index to inspect; fall back to any index if
        # anomalies are not available.
        candidate_indices = display_smoothed.index.tolist()
        default_index = candidate_indices[len(candidate_indices) // 2] if candidate_indices else 0

        if pct_anoms_df is not None and not pct_anoms_df.empty:
            default_index = int(pct_anoms_df["index"].iloc[0])

        anomaly_index = st.number_input(
            "Anomaly index to inspect", min_value=0, max_value=int(candidate_indices[-1]), value=int(default_index), step=1
        )

        try:
            model, device = load_model(num_channels=num_channels)
        except Exception as exc:  # pragma: no cover - runtime guard
            st.warning(f"Unable to load model for contributions: {exc}")
            contributions = {}
        else:
            # Find a window that covers the chosen index.
            num_windows = all_windows.shape[0]
            chosen_window = None
            for w in range(num_windows):
                start = int(window_start_indices[w])
                end = start + window_size - 1
                if start <= anomaly_index <= end:
                    chosen_window = all_windows[w]
                    break

            if chosen_window is None:
                contributions = {}
            else:
                contributions = compute_channel_contributions(
                    model=model,
                    device=device,
                    window=chosen_window,
                    channel_names=channel_names,
                )

        render_contribution_chart(contributions)

    st.markdown("---")
    st.subheader("Reporting")

    if st.button("Generate Full Report"):
        report_path = generate_full_report(
            signal_df=signal_df,
            display_smoothed=display_smoothed,
            percentile_anoms=pct_anoms_df,
            channel_contributions=contributions if "contributions" in locals() else None,
        )
        st.success(f"Full report written to {report_path}")
        with report_path.open("r", encoding="utf-8") as f:
            st.download_button(
                label="Download Report JSON",
                data=f.read(),
                file_name="streamlit_report.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()
