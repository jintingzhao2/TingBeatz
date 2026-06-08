import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..constants import FEATURE_COLUMNS


def fit_feature_scaler(
    df: pd.DataFrame, feature_columns: list[str] = FEATURE_COLUMNS
) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(df[feature_columns])
    return scaler


def scale_features(
    scaler: StandardScaler,
    df: pd.DataFrame,
    feature_columns: list[str] = FEATURE_COLUMNS,
) -> np.ndarray:
    return scaler.transform(df[feature_columns])
