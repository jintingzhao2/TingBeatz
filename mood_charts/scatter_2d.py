import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from mood_pipeline.constants import PRINCIPAL_COMPONENT_COLUMNS


def build_mood_scatter_figure(df: pd.DataFrame) -> go.Figure:
    component_one, component_two = PRINCIPAL_COMPONENT_COLUMNS
    figure = px.scatter(
        df,
        x=component_one,
        y=component_two,
        color="mood",
        opacity=0.55,
        hover_data=["id", "name", "artists"],
        labels={
            component_one: "PCA component 1",
            component_two: "PCA component 2",
            "mood": "Mood",
        },
        title="Song mood map (PCA of 10 features)",
    )
    figure.update_traces(marker={"size": 6})
    figure.update_layout(
        height=480,
        dragmode="select",
        legend={"orientation": "h", "y": -0.2},
    )
    return figure
