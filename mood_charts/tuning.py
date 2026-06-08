import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mood_pipeline.constants import CLUSTER_COUNT


PANELS = (
    (
        "inertia",
        "Inertia",
    ),
    (
        "marginal_inertia_drop",
        "Inertia gained by cluster k",
    ),
    (
        "silhouette_score",
        "Silhouette (higher = better)",
    ),
)

SUBPLOT_TITLES = [
    "Elbow (inertia)",
    "Marginal inertia drop",
    "Silhouette (declines with k — no sharp elbow)",
]

SILHOUETTE_WINNER_CLUSTER_COUNT = 6
CLUSTER_AXIS_TICKS: range = range(4, 26, 2)


def build_cluster_tuning_figure(
    df: pd.DataFrame,
) -> go.Figure:
    figure = make_subplots(rows=1, cols=3, subplot_titles=SUBPLOT_TITLES)

    for column, (value_column, y_label) in enumerate(PANELS, start=1):
        _add_metric_panel(
            figure=figure, df=df, value_column=value_column, column=column
        )
        _mark_reference_lines(
            figure=figure,
            column=column,
            silhouette_winner_cluster_count=SILHOUETTE_WINNER_CLUSTER_COUNT,
            chosen_cluster_count=CLUSTER_COUNT,
        )
        figure.update_yaxes(title_text=y_label, row=1, col=column)
    figure.update_xaxes(title_text="k (clusters)", tickvals=list(CLUSTER_AXIS_TICKS))
    figure.update_layout(height=400, showlegend=False, margin=dict(t=60))
    return figure


def _add_metric_panel(
    figure: go.Figure,
    df: pd.DataFrame,
    value_column: str,
    column: int,
) -> None:
    figure.add_scatter(
        x=df["cluster_count"],
        y=df[value_column],
        mode="lines+markers",
        row=1,
        col=column,
    )


def _mark_reference_lines(
    figure: go.Figure,
    column: int,
    silhouette_winner_cluster_count: int,
    chosen_cluster_count: int,
) -> None:
    figure.add_vline(
        x=silhouette_winner_cluster_count,
        line=dict(dash="dot"),
        row=1,
        col=column,
    )
    figure.add_vline(
        x=chosen_cluster_count,
        line=dict(dash="dash"),
        row=1,
        col=column,
    )
