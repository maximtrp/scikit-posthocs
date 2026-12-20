"""Option defaults passed to SciPy and the balance rule behind Tamhane's warning."""

import itertools
import warnings

import numpy as np
import pytest
from scipy import stats

import scikit_posthocs as sp
from tests._statistical_references import pairwise

# Pairs of limits on the ratios of sample sizes and of squared standard errors. A pair of
# groups is balanced if it satisfies both limits of any row, in either direction.
BALANCE_LIMITS = [(10 / 9, np.inf), (np.inf, 10 / 9), (5 / 4, 2), (3 / 2, 4 / 3)]
SIZES = [(10, 9), (9, 8), (5, 4), (13, 10), (3, 2), (8, 5)]
ERROR_RATIOS = [limit * (1 + shift) for limit in (10 / 9, 4 / 3, 2) for shift in (-1e-6, 1e-6)]


def sample_with_squared_error(size, squared_error):
    values = np.arange(size, dtype=float)
    return (values - values.mean()) * np.sqrt(squared_error * size / values.var(ddof=1))


def is_balanced(size_ratio, error_ratio):
    size_ratio, error_ratio = (max(r, 1 / r) for r in (size_ratio, error_ratio))
    return any(size_ratio <= size and error_ratio <= error for size, error in BALANCE_LIMITS)


def balance_warnings(samples):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sp.posthoc_tamhane(samples, welch=False)
    return sum("not balanced" in str(warning.message) for warning in caught)


@pytest.mark.parametrize("sizes", SIZES + [pair[::-1] for pair in SIZES])
@pytest.mark.parametrize("error_ratio", ERROR_RATIOS + [1 / ratio for ratio in ERROR_RATIOS])
def test_tamhane_warns_exactly_outside_the_balance_limits(sizes, error_ratio):
    first, second = sizes
    samples = [
        sample_with_squared_error(first, 4 * error_ratio),
        sample_with_squared_error(second, 4.0),
    ]

    assert balance_warnings(samples) == (not is_balanced(first / second, error_ratio))


def test_tamhane_warns_once_for_each_unbalanced_pair():
    # Only the pairs 4-5 and 12-13 are similar enough in size for a fivefold error ratio.
    designs = [(4, 1.0), (5, 1.5), (12, 5.0), (13, 7.5)]
    samples = [sample_with_squared_error(size, error) for size, error in designs]

    assert balance_warnings(samples) == 4


@pytest.mark.parametrize("seed", range(4))
def test_wilcoxon_defaults_match_scipy_defaults(seed):
    samples = np.random.default_rng(seed).integers(0, 9, size=(3, 14)).astype(float)

    for method in ("auto", "approx"):
        expected = pairwise(
            3, lambda i, j, m=method: stats.wilcoxon(samples[i], samples[j], method=m).pvalue
        )
        np.testing.assert_allclose(sp.posthoc_wilcoxon(list(samples), method=method), expected)
    corrected = sp.posthoc_wilcoxon(list(samples), method="approx", correction=True).to_numpy()
    assert all(corrected[i, j] != expected[i, j] for i, j in itertools.combinations(range(3), 2))


def test_anderson_uses_midranks_by_default():
    samples = [[1, 2, 2, 3, 3, 5], [2, 3, 3, 4, 5, 5]]

    default, midrank, right = (
        sp.posthoc_anderson(samples, **kwargs).iloc[0, 1]
        for kwargs in ({}, {"midrank": True}, {"midrank": False})
    )

    assert default == midrank != right
