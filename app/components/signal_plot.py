"""Signal plotting component for the Streamlit dashboard.

The full implementation will be added once the data pipeline is ready.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd
import plotly.express as px
import streamlit as st


def render_signal_plot(df: pd.DataFrame, channels: Sequence[str]) -> None:
    """Render a basic multi-channel time-series plot.

    Parameters
    ----------
    df:
        DataFrame indexed by time with one column per channel.
    channels:
        Subset of column names to display.
    """

    if not channels:
        st.info("Select at least one channel to display.")
        return

    fig = px.line(df[channels])
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, width="stretch")
