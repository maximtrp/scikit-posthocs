from functools import cache

import numpy as np
import pytest
from scipy import stats


@pytest.fixture(autouse=True, scope="session")
def reuse_studentized_range_integrals():
    """SciPy integrates this distribution numerically, and many tests need the same values."""
    distribution = type(stats.studentized_range)
    original = distribution.sf

    @cache
    def integrate(q, k, df):
        return original(stats.studentized_range, q, k, df)

    def sf(self, q, k, df):
        return np.vectorize(integrate, otypes=[float])(q, k, df)[()]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(distribution, "sf", sf)
        yield


@pytest.fixture(autouse=True)
def preserve_numpy_random_state():
    """Legacy RNG seeding in one test must not affect later tests."""
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)
