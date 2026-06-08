import pandas as pd

from ..constants import FEATURE_COLUMNS


def build_cluster_profile(
    df: pd.DataFrame,
    feature_columns: list[str] = FEATURE_COLUMNS,
) -> pd.DataFrame:
    profile = df.groupby("cluster")[feature_columns].mean()
    return profile.assign(song_count=df["cluster"].value_counts().sort_index())
