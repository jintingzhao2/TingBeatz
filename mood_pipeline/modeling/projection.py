import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ..constants import (
    PRINCIPAL_COMPONENT_COLUMNS,
    PRINCIPAL_COMPONENT_COUNT,
    RANDOM_SEED,
)
from ..results import ComponentRange, PrincipalComponentProjection


def project_with_pca(
    feature_matrix: np.ndarray,
    component_count: int = PRINCIPAL_COMPONENT_COUNT,
) -> PrincipalComponentProjection:
    pca = PCA(n_components=component_count, random_state=RANDOM_SEED)
    coordinates = pca.fit_transform(feature_matrix)
    return PrincipalComponentProjection(
        coordinates=coordinates,
        explained_variance_ratio=pca.explained_variance_ratio_,
    )


def attach_principal_components(
    tracks: pd.DataFrame,
    coordinates: np.ndarray,
    row_indices: np.ndarray | None = None,
    component_columns: list[str] = PRINCIPAL_COMPONENT_COLUMNS,
) -> pd.DataFrame:
    selected = tracks if row_indices is None else tracks.iloc[row_indices].copy()
    selected_coordinates = (
        coordinates if row_indices is None else coordinates[row_indices]
    )
    selected[component_columns] = selected_coordinates[:, : len(component_columns)]
    return selected


def component_bounds(coordinates: np.ndarray, axis: int) -> ComponentRange:
    return ComponentRange(
        minimum=float(coordinates[:, axis].min()),
        maximum=float(coordinates[:, axis].max()),
    )
