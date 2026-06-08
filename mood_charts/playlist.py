import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from mood_pipeline.constants import COUNT_COLUMN, PERCENT_COLUMN


PLAYLIST_CHART_HEIGHT = 320


def build_playlist_mood_chart(mood_breakdown: pd.DataFrame) -> go.Figure:
    figure = px.bar(
        mood_breakdown,
        x=PERCENT_COLUMN,
        y="mood",
        color="mood",
        orientation="h",
        text=mood_breakdown[PERCENT_COLUMN].map(lambda share: f"{share:.0f}%"),
        custom_data=[COUNT_COLUMN],
        labels={PERCENT_COLUMN: "% of songs", "mood": ""},
        title="Playlist mood breakdown",
    )
    figure.update_traces(
        hovertemplate="%{y}: %{x:.1f}% (%{customdata[0]} songs)<extra></extra>"
    )
    figure.update_layout(
        height=PLAYLIST_CHART_HEIGHT,
        showlegend=False,
        yaxis=dict(categoryorder="total ascending"),
    )
    return figure
