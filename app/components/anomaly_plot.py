"""Anomaly score plotting component for the Streamlit dashboard.

A more complete implementation will follow in later phases.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st


def render_anomaly_plot(scores: pd.Series, threshold: float | None = None) -> None:
    """Plot anomaly scores over time with an optional threshold line."""

    df = scores.to_frame(name="score")
    fig = px.line(df, y="score")

    if threshold is not None:
        fig.add_hline(y=threshold, line_dash="dash", line_color="red")

    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, width="stretch")
