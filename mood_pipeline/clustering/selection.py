from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from .kmeans import fit_kmeans
from ..constants import RANDOM_SEED
from ..results import ClusterCountMetrics

TUNING_INITIALIZATION_COUNT = 2
TUNING_SILHOUETTE_SAMPLE_SIZE = 4_000


def evaluate_cluster_count(
    feature_matrix: np.ndarray, cluster_count: int
) -> ClusterCountMetrics:
    model = fit_kmeans(
        feature_matrix=feature_matrix,
        cluster_count=cluster_count,
        n_init=TUNING_INITIALIZATION_COUNT,
    )
    score = silhouette_score(
        feature_matrix,
        model.labels_,
        sample_size=TUNING_SILHOUETTE_SAMPLE_SIZE,
        random_state=RANDOM_SEED,
    )
    return ClusterCountMetrics(
        cluster_count=cluster_count,
        inertia=model.inertia_,
        silhouette_score=score,
    )


def evaluate_cluster_counts(
    feature_matrix: np.ndarray, cluster_counts: Iterable[int]
) -> pd.DataFrame:
    metrics = [
        evaluate_cluster_count(
            feature_matrix=feature_matrix, cluster_count=cluster_count
        )
        for cluster_count in cluster_counts
    ]
    tuning_frame = pd.DataFrame(
        {
            "cluster_count": [metric.cluster_count for metric in metrics],
            "inertia": [metric.inertia for metric in metrics],
            "silhouette_score": [metric.silhouette_score for metric in metrics],
        }
    )
    return tuning_frame.assign(
        marginal_inertia_drop=lambda df: df["inertia"].diff().mul(-1)
    )
