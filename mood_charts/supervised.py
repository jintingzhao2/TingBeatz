import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mood_pipeline.constants import (
    FEATURE_COLUMN,
    IMPORTANCE_COLUMN,
    MEAN_ABSOLUTE_COEFFICIENT_COLUMN,
)

IMPORTANCE_BAR_COLOR = "#55A868"
COEFFICIENT_BAR_COLOR = "#4C72B0"
FEATURE_FIGURE_HEIGHT = 460


def build_feature_influence_figure(
    importance_frame: pd.DataFrame, coefficient_frame: pd.DataFrame
) -> go.Figure:
    figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            "Random Forest - feature importance",
            "Logistic Regression - feature importance",
        ],
    )
    _add_horizontal_bars(
        figure,
        importance_frame,
        value_column=IMPORTANCE_COLUMN,
        color=IMPORTANCE_BAR_COLOR,
        column=1,
    )
    _add_horizontal_bars(
        figure,
        coefficient_frame,
        value_column=MEAN_ABSOLUTE_COEFFICIENT_COLUMN,
        color=COEFFICIENT_BAR_COLOR,
        column=2,
    )
    figure.update_layout(
        height=FEATURE_FIGURE_HEIGHT, showlegend=False, margin=dict(t=60)
    )
    return figure


def _add_horizontal_bars(
    figure: go.Figure,
    frame: pd.DataFrame,
    value_column: str,
    color: str,
    column: int,
) -> None:
    ordered = frame.sort_values(value_column)
    figure.add_bar(
        x=ordered[value_column],
        y=ordered[FEATURE_COLUMN],
        orientation="h",
        marker={"color": color},
        row=1,
        col=column,
    )
