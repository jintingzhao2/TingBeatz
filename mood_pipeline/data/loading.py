import pandas as pd
from ..constants import FEATURE_COLUMNS, COLUMNS_TO_KEEP


def load_track_features(dataset_path: str) -> pd.DataFrame:
    return pd.read_csv(dataset_path)


def clean_spotify_1million_tracks(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Cleaning the data from https://www.kaggle.com/datasets/amitanshjoshi/spotify-1million-tracks"""
    return (
        df.drop(columns="Unnamed: 0")
        .drop_duplicates(subset=["artist_name", "track_name"])
        .rename(
            columns={"artist_name": "artists", "track_name": "name", "track_id": "id"}
        )[COLUMNS_TO_KEEP]
    )


def clean_spotify_dataset_19212020_600k_tracks(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Cleaning the data from https://www.kaggle.com/datasets/yamaerenay/spotify-dataset-19212020-600k-tracks"""
    return df[COLUMNS_TO_KEEP].drop_duplicates(subset=["artists", "name"])


def clean_spotify_12m_songs(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Cleaning the data from https://www.kaggle.com/datasets/rodolfofigueroa/spotify-12m-songs/data"""
    return df[COLUMNS_TO_KEEP].dropna().drop_duplicates(subset=["name", "artists"])


def merge_datasets(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    df3: pd.DataFrame,
) -> pd.DataFrame:
    """Merging the three datasets together, dropping duplicates."""
    return (
        pd.concat([df1, df2, df3])
        .drop_duplicates(subset=["id"])
        .drop_duplicates(subset=["name", "artists"])
        .dropna(subset=FEATURE_COLUMNS)
        .reset_index(drop=True)
    )
