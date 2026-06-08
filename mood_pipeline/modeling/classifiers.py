from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

from ..constants import (
    FEATURE_COLUMN,
    FEATURE_COLUMNS,
    IMPORTANCE_COLUMN,
    LOGISTIC_REGRESSION_MAX_ITERATIONS,
    MEAN_ABSOLUTE_COEFFICIENT_COLUMN,
    MOOD_NAMES_BY_CLUSTER,
    RANDOM_FOREST_TREE_COUNT,
    RANDOM_SEED,
)
from ..results import ClassifierEvaluation, SupervisedDataSplit
from .sampling import select_random_indices

SUPERVISED_SAMPLE_SIZE = 100_000
TEST_SET_FRACTION = 0.2


def create_supervised_split(
    feature_matrix: np.ndarray,
    cluster_labels: np.ndarray,
    sample_size: int = SUPERVISED_SAMPLE_SIZE,
    test_fraction: float = TEST_SET_FRACTION,
) -> SupervisedDataSplit:
    sample_indices = select_random_indices(
        population_size=feature_matrix.shape[0], sample_size=sample_size
    )
    sampled_features = feature_matrix[sample_indices]
    sampled_labels = cluster_labels[sample_indices]
    training_features, test_features, training_labels, test_labels = train_test_split(
        sampled_features,
        sampled_labels,
        test_size=test_fraction,
        stratify=sampled_labels,
        random_state=RANDOM_SEED,
    )
    return SupervisedDataSplit(
        training_features=training_features,
        test_features=test_features,
        training_labels=training_labels,
        test_labels=test_labels,
    )


def train_logistic_regression(
    training_features: np.ndarray, training_labels: np.ndarray
) -> LogisticRegression:
    model = LogisticRegression(max_iter=LOGISTIC_REGRESSION_MAX_ITERATIONS)
    model.fit(training_features, training_labels)
    return model


def train_random_forest(
    training_features: np.ndarray, training_labels: np.ndarray
) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=RANDOM_FOREST_TREE_COUNT, n_jobs=-1, random_state=RANDOM_SEED
    )
    model.fit(training_features, training_labels)
    return model


def evaluate_classifier(
    classifier: Any, test_features: np.ndarray, test_labels: np.ndarray
) -> ClassifierEvaluation:
    predictions = classifier.predict(test_features)
    return ClassifierEvaluation(
        accuracy=float(accuracy_score(test_labels, predictions)),
        macro_f1_score=float(f1_score(test_labels, predictions, average="macro")),
        predictions=predictions,
        confusion_matrix=confusion_matrix(test_labels, predictions),
    )


def build_model_comparison(
    logistic_evaluation: ClassifierEvaluation,
    random_forest_evaluation: ClassifierEvaluation,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": ["Logistic Regression", "Random Forest"],
            "accuracy": [
                round(logistic_evaluation.accuracy, 3),
                round(random_forest_evaluation.accuracy, 3),
            ],
            "macro_f1": [
                round(logistic_evaluation.macro_f1_score, 3),
                round(random_forest_evaluation.macro_f1_score, 3),
            ],
        }
    )


def build_classification_report(
    test_labels: np.ndarray,
    predictions: np.ndarray,
    mood_names_by_cluster: dict[int, str] = MOOD_NAMES_BY_CLUSTER,
) -> pd.DataFrame:
    report = classification_report(
        test_labels, predictions, output_dict=True, zero_division=0
    )
    cluster_to_name = {
        str(cluster): name for cluster, name in mood_names_by_cluster.items()
    }
    return pd.DataFrame(report).transpose().rename(index=cluster_to_name).round(3)


def build_feature_importance(
    random_forest: RandomForestClassifier,
    feature_columns: list[str] = FEATURE_COLUMNS,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            FEATURE_COLUMN: list(feature_columns),
            IMPORTANCE_COLUMN: random_forest.feature_importances_,
        }
    )


def build_logistic_coefficient_magnitudes(
    logistic_regression: LogisticRegression,
    feature_columns: list[str] = FEATURE_COLUMNS,
) -> pd.DataFrame:
    mean_absolute_coefficient = np.abs(logistic_regression.coef_).mean(axis=0)
    return pd.DataFrame(
        {
            FEATURE_COLUMN: list(feature_columns),
            MEAN_ABSOLUTE_COEFFICIENT_COLUMN: mean_absolute_coefficient,
        }
    )
