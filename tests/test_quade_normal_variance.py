from math import erfc, sqrt

import numpy as np
import pytest
from scipy import stats

import scikit_posthocs as sp
from tests._input_cases import block_input


@pytest.mark.parametrize("input_type", ["array", "melted"])
@pytest.mark.parametrize("p_adjust", [None, "bonferroni"])
@pytest.mark.parametrize(
    "values",
    [
        np.array([[2, -1, 2]]),
        np.array([[0, 1, 1, 4], [4, 5, 5, 8], [10, 10, 10, 10], [0, 5, 2, 2]]),
    ],
    ids=["single-block", "tied-values-and-ranges"],
)
def test_quade_normal_matches_permuted_null_variance(input_type, p_adjust, values):
    data, kwargs = block_input(values, input_type)
    k = values.shape[1]
    ranks = stats.rankdata(values, axis=1)
    weights = stats.rankdata(np.ptp(values, axis=1))
    weighted_ranks = ranks * weights[:, None]
    off_diagonal = ~np.eye(k, dtype=bool)
    null_differences = np.array([0.0])
    for block in weighted_ranks:
        # A fixed treatment pair can receive any ordered pair of distinct positions.
        pair_differences = (block[:, None] - block)[off_diagonal]
        null_differences = np.add.outer(null_differences, pair_differences).ravel()

    first, second = np.triu_indices(k, 1)
    observed_differences = (weighted_ranks[:, first] - weighted_ranks[:, second]).sum(axis=0)
    p_values = 2 * stats.norm.sf(np.abs(observed_differences) / null_differences.std())
    if p_adjust:
        p_values = np.minimum(1, p_values * len(p_values))
    expected = np.eye(k)
    expected[first, second] = expected[second, first] = p_values

    actual = sp.posthoc_quade(data, dist="normal", p_adjust=p_adjust, **kwargs)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("input_type", ["array", "melted"])
def test_quade_normal_zero_variance_with_distinct_block_levels(input_type):
    values = np.broadcast_to(np.array([-5, 0, 8])[:, None], (3, 4))
    data, kwargs = block_input(values, input_type)

    with np.errstate(all="raise"):
        actual = sp.posthoc_quade(data, dist="normal", p_adjust="bonferroni", **kwargs)

    np.testing.assert_array_equal(actual, np.ones((4, 4)))


@pytest.mark.parametrize("input_type", ["array", "melted"])
def test_quade_normal_preserves_tiny_tail_probability(input_type):
    n_blocks = 200
    data, kwargs = block_input(np.tile([0, 1, 1, 2], (n_blocks, 1)), input_type)
    # Each block contributes an extreme-rank gap of 3 with null variance 3
    # before applying the common block weight, which cancels.
    expected = erfc(sqrt(3 * n_blocks / 2))

    actual = sp.posthoc_quade(data, dist="normal", **kwargs)

    np.testing.assert_allclose(actual.iloc[0, 3], expected, rtol=1e-12, atol=0)
