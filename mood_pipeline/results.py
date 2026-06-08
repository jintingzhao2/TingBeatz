from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ClusterCountMetrics:
    cluster_count: int
    inertia: float
    silhouette_score: float


@dataclass(eq=False)
class PrincipalComponentProjection:
    coordinates: np.ndarray
    explained_variance_ratio: np.ndarray


@dataclass(eq=False)
class SupervisedDataSplit:
    training_features: np.ndarray
    test_features: np.ndarray
    training_labels: np.ndarray
    test_labels: np.ndarray


@dataclass(eq=False)
class ClassifierEvaluation:
    accuracy: float
    macro_f1_score: float
    predictions: np.ndarray
    confusion_matrix: np.ndarray


@dataclass(frozen=True)
class SpotifyReference:
    kind: str
    identifier: str


@dataclass(frozen=True)
class ComponentRange:
    minimum: float
    maximum: float


@dataclass(eq=False)
class MoodTaggingResult:
    tagged_tracks: pd.DataFrame
    dropped_track_count: int
