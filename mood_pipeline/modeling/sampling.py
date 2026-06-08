import numpy as np

from ..constants import RANDOM_SEED

TUNING_SAMPLE_SIZE = 200_000


def select_random_indices(
    population_size: int,
    sample_size: int = TUNING_SAMPLE_SIZE,
) -> np.ndarray:
    generator = np.random.default_rng(RANDOM_SEED)
    return generator.choice(
        population_size, size=min(sample_size, population_size), replace=False
    )
