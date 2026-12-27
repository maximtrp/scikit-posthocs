import numpy as np
import pandas as pd
import pytest

import scikit_posthocs as sp


@pytest.mark.parametrize(
    "function",
    [sp.posthoc_lsd, sp.posthoc_snk, sp.posthoc_duncan, sp.posthoc_vanwaerden],
)
def test_independent_posthoc_missing_values_match_complete_input(function):
    complete = [[1, 2, 4, 5, 8], [3, 5, 6, 9, 10], [2, 4, 7, 8, 12]]
    padded = [group + [np.nan] for group in complete]

    expected = function(complete)
    actual = function(padded)

    np.testing.assert_allclose(actual, expected)
    np.testing.assert_array_equal(actual.index, expected.index)


def test_npm_missing_values_match_complete_input():
    complete = [[1, 2, 4, 5, 8], [3, 5, 6, 9, 10], [2, 4, 7, 8, 12]]
    padded = [group + [np.nan] for group in complete]

    np.random.seed(123)
    expected = sp.posthoc_npm_test(complete, nperm=100)
    np.random.seed(123)
    actual = sp.posthoc_npm_test(padded, nperm=100)

    np.testing.assert_allclose(actual, expected)
    np.testing.assert_array_equal(actual.index, expected.index)


@pytest.mark.parametrize("function", [sp.posthoc_mannwhitney, sp.posthoc_tukey_hsd])
@pytest.mark.parametrize("input_type", ["list", "array", "dataframe"])
def test_unequal_groups_padded_with_missing_values_match_complete_input(function, input_type):
    complete = [[1, 2, 4, 5, 8], [3, 5, 6, 9], [2, 4, 7, 8, 12, 13]]
    padded = [group + [np.nan] * (6 - len(group)) for group in complete]
    kwargs = {}
    if input_type == "array":
        padded = np.array(padded)
    elif input_type == "dataframe":
        padded = pd.DataFrame({"value": np.ravel(padded), "group": [1] * 6 + [2] * 6 + [3] * 6})
        kwargs = {"val_col": "value", "group_col": "group"}

    pd.testing.assert_frame_equal(function(padded, **kwargs), function(complete))


@pytest.mark.parametrize("function", [sp.test_mackwolfe, sp.test_osrt, sp.test_jonckheere])
def test_independent_omnibus_missing_values_match_complete_input(function):
    complete = [[1, 2, 4, 5, 8], [3, 5, 6, 9, 10], [2, 4, 7, 8, 12]]
    padded = [group + [np.nan] for group in complete]
    kwargs = {"p": 1} if function is sp.test_mackwolfe else {}

    expected = function(complete, **kwargs)
    actual = function(padded, **kwargs)

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    "function",
    [sp.posthoc_mannwhitney, sp.posthoc_tukey_hsd, sp.posthoc_scheffe],
)
def test_independent_posthoc_missing_group_matches_complete_input(function):
    complete = pd.DataFrame(
        {
            "value": [1, 2, 4, 5, 7, 8, 10, 12, 13],
            "group": ["a"] * 3 + ["b"] * 3 + ["c"] * 3,
        }
    )
    incomplete = pd.concat(
        [complete, pd.DataFrame({"value": [1000], "group": [None]})],
        ignore_index=True,
    )

    expected = function(complete, val_col="value", group_col="group")
    actual = function(incomplete, val_col="value", group_col="group")

    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("input_type", ["list", "dataframe", "array"])
def test_wilcoxon_rejects_missing_paired_observations(input_type):
    samples = [[1, 2, np.nan, 4], [1, 3, 5, 7]]
    kwargs = {}
    if input_type == "dataframe":
        data = pd.DataFrame(
            {
                "value": samples[0] + samples[1],
                "group": ["a"] * 4 + ["b"] * 4,
            }
        )
        kwargs = {"val_col": "value", "group_col": "group"}
    elif input_type == "array":
        data = np.array(
            [(value, group) for group, sample in enumerate(samples) for value in sample]
        )
    else:
        data = samples

    with pytest.raises(ValueError, match="missing paired observations"):
        sp.posthoc_wilcoxon(data, **kwargs)


COMPLETE_BLOCK_POSTHOCS = [
    (sp.posthoc_nemenyi_friedman, {}),
    (sp.posthoc_conover_friedman, {}),
    (sp.posthoc_siegel_friedman, {}),
    (sp.posthoc_miller_friedman, {}),
    (sp.posthoc_quade, {}),
    (sp.posthoc_demsar, {"control": 0}),
]


@pytest.mark.parametrize(("function", "kwargs"), COMPLETE_BLOCK_POSTHOCS)
def test_complete_block_posthoc_drops_entire_incomplete_block(function, kwargs):
    complete = np.array(
        [
            [31.0, 27.0, 24.0],
            [31.0, 28.0, 31.0],
            [45.0, 29.0, 46.0],
            [21.0, 18.0, 48.0],
            [42.0, 36.0, 46.0],
            [32.0, 17.0, 40.0],
        ]
    )
    incomplete = np.insert(complete, 2, [50.0, np.nan, 52.0], axis=0)

    expected = function(complete, **kwargs)
    actual = function(incomplete, **kwargs)

    np.testing.assert_allclose(actual, expected)
    np.testing.assert_array_equal(actual.index, expected.index)


def test_page_drops_entire_incomplete_block():
    complete = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 8.0]])
    incomplete = np.insert(complete, 1, [2.0, np.nan, 6.0], axis=0)

    expected = sp.test_page(complete)
    actual = sp.test_page(incomplete)

    np.testing.assert_allclose(actual, expected)


OUTLIER_SAMPLE = np.array([1.0, np.nan, 3.0, 2.0, 100.0, 4.0, np.nan, 5.0])


def test_iqr_ignores_and_keeps_missing_values():
    outlier = OUTLIER_SAMPLE == 100

    def iqr(ret):
        return sp.outliers_iqr(OUTLIER_SAMPLE, ret=ret)

    np.testing.assert_array_equal(iqr("filtered"), OUTLIER_SAMPLE[~outlier])
    np.testing.assert_array_equal(iqr("outliers"), [100])
    np.testing.assert_array_equal(iqr("indices"), np.flatnonzero(~outlier))
    np.testing.assert_array_equal(iqr("outliers_indices"), [4])


@pytest.mark.parametrize(
    "function, kwargs",
    [(sp.outliers_grubbs, {}), (sp.outliers_tietjen, {"k": 1})],
)
@pytest.mark.parametrize("dtype", [float, object])
def test_single_step_outlier_tests_ignore_and_keep_missing_values(function, kwargs, dtype):
    values = OUTLIER_SAMPLE.astype(dtype)
    assert function(values, hypo=True, **kwargs)
    filtered = function(values, **kwargs)
    assert filtered.dtype == values.dtype
    np.testing.assert_array_equal(filtered.astype(float), OUTLIER_SAMPLE[OUTLIER_SAMPLE != 100])


def test_gesd_ignores_and_keeps_missing_values(capsys):
    complete = OUTLIER_SAMPLE[~np.isnan(OUTLIER_SAMPLE)]
    sp.outliers_gesd(complete, 2, report=True)
    expected_report = capsys.readouterr().out

    filtered = sp.outliers_gesd(OUTLIER_SAMPLE, 2, report=True)

    assert capsys.readouterr().out == expected_report
    np.testing.assert_array_equal(filtered, [1, 2, 3, 4, 5, np.nan, np.nan])
    np.testing.assert_array_equal(
        sp.outliers_gesd(OUTLIER_SAMPLE, 2, hypo=True), OUTLIER_SAMPLE == 100
    )
