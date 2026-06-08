import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from ..constants import (
    KMEANS_INITIALIZATION_COUNT,
    MOOD_NAMES_BY_CLUSTER,
    RANDOM_SEED,
)


def fit_kmeans(
    feature_matrix: np.ndarray,
    cluster_count: int,
    n_init: int = KMEANS_INITIALIZATION_COUNT,
) -> KMeans:
    model = KMeans(n_clusters=cluster_count, n_init=n_init, random_state=RANDOM_SEED)
    model.fit(feature_matrix)
    return model


def predict_cluster_labels(
    kmeans_model: KMeans, feature_matrix: np.ndarray
) -> np.ndarray:
    return kmeans_model.predict(feature_matrix)


def attach_cluster_labels(
    df: pd.DataFrame,
    cluster_labels: np.ndarray,
) -> pd.DataFrame:
    return df.assign(cluster=cluster_labels)


def assign_mood_names(
    df: pd.DataFrame,
    mood_names_by_cluster: dict[int, str] = MOOD_NAMES_BY_CLUSTER,
) -> pd.DataFrame:
    return df.assign(mood=df["cluster"].map(mood_names_by_cluster))
