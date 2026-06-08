from typing import Any

import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..constants import (
    COUNT_COLUMN,
    FEATURE_COLUMNS,
    MOOD_NAMES_BY_CLUSTER,
    PERCENT_COLUMN,
)
from ..results import MoodTaggingResult


def predict_moods(
    audio_features: pd.DataFrame,
    classifier: Any,
    scaler: StandardScaler,
    feature_columns: list[str] = FEATURE_COLUMNS,
    mood_names_by_cluster: dict[int, str] = MOOD_NAMES_BY_CLUSTER,
) -> MoodTaggingResult:
    taggable_df = (
        _coerce_features_to_numeric(audio_features, feature_columns)
        .dropna(subset=feature_columns)
        .reset_index(drop=True)
    )
    dropped_track_count = len(audio_features) - len(taggable_df)
    if taggable_df.empty:
        return MoodTaggingResult(
            tagged_tracks=taggable_df, dropped_track_count=dropped_track_count
        )
    tagged = _apply_classifier(
        df=taggable_df,
        classifier=classifier,
        scaler=scaler,
        feature_columns=feature_columns,
        mood_names_by_cluster=mood_names_by_cluster,
    )
    return MoodTaggingResult(
        tagged_tracks=tagged, dropped_track_count=dropped_track_count
    )


def _coerce_features_to_numeric(
    audio_features: pd.DataFrame, feature_columns: list[str]
) -> pd.DataFrame:
    prepared = audio_features.copy()
    prepared[feature_columns] = prepared[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    return prepared


def _apply_classifier(
    df: pd.DataFrame,
    classifier: Any,
    scaler: StandardScaler,
    feature_columns: list[str],
    mood_names_by_cluster: dict[int, str],
) -> pd.DataFrame:
    feature_matrix = scaler.transform(df[feature_columns])
    return df.assign(cluster=classifier.predict(feature_matrix)).assign(
        mood=lambda df: df["cluster"].map(mood_names_by_cluster)
    )


def mood_breakdown(
    tagged_tracks: pd.DataFrame,
) -> pd.DataFrame:
    counts = tagged_tracks["mood"].value_counts()
    percent = (counts / counts.sum() * 100).round(1)
    return pd.DataFrame(
        {
            "mood": counts.index,
            COUNT_COLUMN: counts.to_numpy(),
            PERCENT_COLUMN: percent.to_numpy(),
        }
    )
