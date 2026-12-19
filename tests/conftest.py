import gc

import numpy as np
import pytest


def pytest_collection_finish():
    # The statsmodels Holm reference runs gc.collect() on every call; freezing
    # the objects created by imports keeps these full collections cheap.
    gc.collect()
    gc.freeze()


@pytest.fixture(autouse=True)
def preserve_numpy_random_state():
    """Legacy RNG seeding in one test must not affect later tests."""
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)
