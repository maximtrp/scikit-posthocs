import numpy as np
import pandas as pd
import pytest

import scikit_posthocs as sp
from tests._statistical_references import ordered_range_sf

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
    assert pval == pytest.approx(ordered_range_sf(expected, [5, 5, 5], 12), abs=1e-3)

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
    assert pval > 0.999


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


@pytest.mark.parametrize(
    "dtype,offset,scale",
    [(dtype, 0, 1) for dtype in (np.uint8, np.uint16, np.uint32, np.uint64)]
    + [(dtype, np.iinfo(dtype).min, 1) for dtype in (np.int8, np.int16, np.int32)]
    + [(np.uint64, 2**63 - 8 * 4096, 4096)],
)
@pytest.mark.parametrize("alternative", ["less", "greater"])
def test_osrt_integer_direction_preserves_moments(dtype, offset, scale, alternative):
    values = [[10, 11, 12], [5, 6, 7], [0, 1, 2]]
    data = np.array([[offset + scale * v for v in group] for group in values], dtype=dtype)
    # Exercise a noncontiguous, read-only input as well as the dtype boundary.
    data = np.repeat(data, 2, axis=1)[:, ::2]
    data.flags.writeable = False
    original = data.copy()

    pval, stat, df = sp.test_osrt(data, alternative=alternative)

    # Exact moments: means (11, 6, 1), SSE=6, df=6; scale and offset cancel.
    expected = 10 * np.sqrt(3) if alternative == "less" else -5 * np.sqrt(3)
    assert stat == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert df == 6
    if alternative == "less":
        # The two-sided range probability covers both directions, which overlap only partly.
        range_p = 0.0000446025452380302957545310086
        assert range_p / 2 < pval < range_p
    else:
        assert pval > 0.999
    reference = sp.test_osrt(np.array(values, dtype=float), alternative=alternative)
    assert pval == pytest.approx(reference[0], rel=1e-12, abs=2e-15)
    np.testing.assert_array_equal(data, original)
    assert data.dtype == original.dtype
    assert not data.flags.writeable


@pytest.mark.parametrize("input_type", ["arrays", "long"])
def test_osrt_unsigned_unbalanced_less(input_type):
    samples = [np.array(g, dtype=np.uint16) for g in [[10, 11, 12, 13], [5, 6, 7], [0, 2]]]
    if input_type == "long":
        data = pd.DataFrame(
            {"value": np.concatenate(samples), "group": ["z"] * 4 + ["m"] * 3 + ["a"] * 2}
        )
        data.index = [4, 4, 2, 2, 8, 8, 1, 1, 0]
        original = data.copy(deep=True)
        actual = sp.test_osrt(data, val_col="value", group_col="group", alternative="less")
        pd.testing.assert_frame_equal(data, original)
    else:
        originals = [sample.copy() for sample in samples]
        actual = sp.test_osrt(samples, alternative="less")
        for sample, original in zip(samples, originals):
            np.testing.assert_array_equal(sample, original)
            assert sample.dtype == original.dtype

    # Fraction moments: sizes (4,3,2), means (23/2,6,1), SSE=9, df=6, q=14.
    assert actual[1] == pytest.approx(14.0, rel=1e-12, abs=1e-12)
    assert actual[2] == 6
    reversed_result = sp.test_osrt(samples[::-1], alternative="greater")
    assert actual[0] == pytest.approx(reversed_result[0], rel=1e-12, abs=2e-15)
    assert actual[1] == pytest.approx(reversed_result[1], rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("sort,expected", [(False, 1), (True, -1)])
def test_osrt_unsigned_less_preserves_categorical_order(sort, expected):
    data = pd.DataFrame(
        {
            "value": np.array([10, 11, 12, 0, 1, 2], dtype=np.uint8),
            "group": pd.Categorical(list("zzzaaa"), categories=["a", "z", "unused"]),
        }
    )
    original = data.copy(deep=True)
    pval, stat, df = sp.test_osrt(
        data, val_col="value", group_col="group", sort=sort, alternative="less"
    )
    assert stat == pytest.approx(expected * 10 * np.sqrt(3), rel=1e-12, abs=1e-12)
    assert df == 4
    if sort:
        assert pval > 0.999
    pd.testing.assert_frame_equal(data, original)
