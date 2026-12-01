import pandas as pd
import pytest

import scikit_posthocs as sp

SAMPLES = [[1, 2, 3, 5, 1], [12, 31, 54, 62, 12], [10, 12, 6, 74, 11]]


@pytest.mark.parametrize(
    "order,expected",
    # Reference h-values from PMCMRplus::osrtTest (alternative = "greater").
    [([0, 1, 2], 3.322852), ([2, 1, 0], 1.212110)],
)
def test_osrt_statistic_depends_on_group_order(order, expected):
    samples = [SAMPLES[i] for i in order]
    _, stat, _ = sp.test_osrt(samples)
    assert stat == pytest.approx(expected, rel=1e-6)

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
