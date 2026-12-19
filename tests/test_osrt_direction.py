import numpy as np
import pandas as pd
import pytest
from scipy import stats

import scikit_posthocs as sp

SAMPLES = [[1, 2, 3, 5, 1], [12, 31, 54, 62, 12], [10, 12, 6, 74, 11]]


@pytest.mark.parametrize(
    "order,expected",
    # Reference h-values from PMCMRplus::osrtTest (alternative = "greater").
    [([0, 1, 2], 3.322852), ([2, 1, 0], 1.212110)],
)
def test_osrt_statistic_depends_on_group_order(order, expected):
    samples = [SAMPLES[i] for i in order]
    pval, stat, _ = sp.test_osrt(samples)
    assert stat == pytest.approx(expected, rel=1e-6)
    # Three groups of five observations leave 12 degrees of freedom.
    assert pval == pytest.approx(stats.studentized_range.sf(expected, 3, 12), rel=1e-5)

    df = pd.DataFrame(
        {
            "value": [value for sample in samples for value in sample],
            "group": [label for label in "zyx" for _ in range(5)],
        }
    )
    _, stat_df, _ = sp.test_osrt(df, val_col="value", group_col="group")
    assert stat_df == pytest.approx(expected, rel=1e-6)


def test_osrt_decreasing_means_do_not_reject():
    pval, stat, _ = sp.test_osrt([[30, 31, 32], [20, 21, 22], [10, 11, 12]])
    assert stat < 0
    assert pval == pytest.approx(1.0)


def test_osrt_unbalanced_matches_hayter_scaling():
    # PMCMRplus omits Hayter's 1/sqrt(2) and rescales the critical value instead.
    pmcmr_stat = 2.7186248549340624
    _, stat, df = sp.test_osrt([[1, 2, 3, 5, 1], [12, 31, 54, 62], [10, 12, 6, 74, 11, 9]])
    assert stat == pytest.approx(pmcmr_stat * np.sqrt(2), rel=1e-9)
    assert df == 12


def test_osrt_less_reverses_the_order():
    samples = [[30, 31, 32], [20, 21, 22], [10, 11, 12]]
    greater = sp.test_osrt(samples[::-1])
    less = sp.test_osrt(samples, alternative="less")
    assert less == pytest.approx(greater)


@pytest.mark.parametrize("sort,expected_sign", [(False, -1), (True, 1)])
def test_osrt_categorical_order_follows_sort(sort, expected_sign):
    df = pd.DataFrame(
        {
            "value": [10, 11, 12, 1, 2, 3],
            "group": pd.Categorical(list("aaabbb"), categories=["b", "a", "unused"]),
        }
    )
    _, stat, _ = sp.test_osrt(df, val_col="value", group_col="group", sort=sort)
    assert np.sign(stat) == expected_sign


@pytest.mark.parametrize(
    "data,message",
    [
        ([[1, 2, 3]], "at least two groups"),
        ([[1], [2]], "more observations than groups"),
    ],
)
def test_osrt_rejects_degenerate_input(data, message):
    with pytest.raises(ValueError, match=message):
        sp.test_osrt(data)


def test_osrt_rejects_unknown_alternative():
    with pytest.raises(ValueError, match="alternative"):
        sp.test_osrt(SAMPLES, alternative="two-sided")
