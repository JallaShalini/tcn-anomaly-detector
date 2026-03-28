"""Channel contribution bar chart component for the Streamlit dashboard.

The chart shows per-channel reconstruction error for a chosen anomaly.
"""

from __future__ import annotations

from typing import Mapping

import pandas as pd
import plotly.express as px
import streamlit as st


def render_contribution_chart(contributions: Mapping[str, float]) -> None:
    """Render a simple bar chart of per-channel contributions."""

    if not contributions:
        st.info("No contribution data available for the selected anomaly.")
        return

    df = pd.DataFrame(
        {
            "channel": list(contributions.keys()),
            "contribution": list(contributions.values()),
        }
    )
    fig = px.bar(df, x="channel", y="contribution")
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, width="stretch")
