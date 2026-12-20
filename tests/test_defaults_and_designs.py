"""Documented defaults and unusual block designs that other tests always spell out or avoid."""

import numpy as np
import pandas as pd
import pytest

import scikit_posthocs as sp
from tests._input_cases import LABELS, independent_samples, long_data

SORTED_BY_DEFAULT = [
    sp.posthoc_conover,
    sp.posthoc_dunn,
    sp.posthoc_nemenyi,
    sp.posthoc_tukey_hsd,
    sp.posthoc_mannwhitney,
]
UNSORTED_BY_DEFAULT = [
    sp.posthoc_anderson,
    sp.posthoc_dscf,
    sp.posthoc_duncan,
    sp.posthoc_dunnett_t3,
    sp.posthoc_games_howell,
    sp.posthoc_lsd,
    sp.posthoc_median,
    sp.posthoc_npm_test,
    sp.posthoc_scheffe,
    sp.posthoc_snk,
    sp.posthoc_tamhane,
    sp.posthoc_ttest,
    sp.posthoc_tukey,
    sp.posthoc_vanwaerden,
    sp.posthoc_wilcoxon,
]
BLOCK_POSTHOCS = [
    (sp.posthoc_nemenyi_friedman, {}),
    (sp.posthoc_conover_friedman, {}),
    (sp.posthoc_siegel_friedman, {}),
    (sp.posthoc_miller_friedman, {}),
    (sp.posthoc_durbin, {}),
    (sp.posthoc_quade, {}),
    (sp.posthoc_demsar, {"control": "z"}),
]
BLOCK_VALUES = np.array([[3.0, 1.0, 2.0], [2.0, 1.0, 3.0], [3.0, 2.0, 1.0], [3.0, 1.0, 2.0]])


@pytest.mark.parametrize("function", SORTED_BY_DEFAULT + UNSORTED_BY_DEFAULT)
def test_independent_posthocs_use_documented_group_order(function):
    data = long_data(independent_samples())

    actual = function(data, val_col="value", group_col="group")

    expected = sorted(LABELS) if function in SORTED_BY_DEFAULT else LABELS
    assert list(actual.index) == list(actual.columns) == expected


@pytest.mark.parametrize("function", [sp.posthoc_steel, sp.posthoc_dunnett])
def test_many_to_one_posthocs_return_an_unsorted_matrix_by_default(function):
    data = long_data(independent_samples())

    actual = function(data, val_col="value", group_col="group", control="a")

    assert list(actual.index) == list(actual.columns) == LABELS


@pytest.mark.parametrize(("function", "kwargs"), BLOCK_POSTHOCS)
def test_block_posthocs_accept_wide_data_in_column_order_by_default(function, kwargs):
    wide = pd.DataFrame(BLOCK_VALUES, columns=LABELS)
    long = wide.rename_axis("block").reset_index()
    long = long.melt("block", var_name="group", value_name="value")

    from_wide = function(wide, **kwargs)
    from_long = function(
        long,
        melted=True,
        y_col="value",
        group_col="group",
        block_col="block",
        block_id_col="block",
        **kwargs,
    )

    assert list(from_wide.index) == list(from_long.index) == LABELS
    np.testing.assert_allclose(from_wide, from_long)


@pytest.mark.parametrize(
    "function", [sp.test_osrt, sp.test_jonckheere, sp.test_mackwolfe, sp.posthoc_npm_test]
)
def test_ordered_tests_follow_group_appearance_by_default(function):
    samples = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.5], [7.0, 8.0, 9.0, 9.5]]
    data = long_data(samples)
    results = []
    for input_data, kwargs in [(samples, {}), (data, {"val_col": "value", "group_col": "group"})]:
        np.random.seed(404)
        results.append(np.asarray(function(input_data, **kwargs)))

    np.testing.assert_allclose(*results)


@pytest.mark.parametrize("alternative", ["greater", "less"])
@pytest.mark.parametrize("seed", range(4))
def test_npm_unequal_groups_match_largest_preceding_contrast(seed, alternative):
    rng = np.random.default_rng(seed)
    sizes = rng.permutation([2, 4, 7, 11])
    values = np.round(rng.normal(np.repeat(np.arange(4) / 3, sizes)), 1)
    bounds = np.cumsum(sizes)[:-1]
    sign, n, permutations = 1 if alternative == "greater" else -1, sizes.sum(), 60

    def statistics(sample):
        pooled = pd.Series(sample * sign).rank().to_numpy()
        means = [ranks.mean() for ranks in np.split(pooled, bounds)]
        result = np.zeros((4, 4))
        for i in range(4):
            for j in range(i + 1, 4):
                result[i, j] = max(
                    (means[j] - means[m])
                    / np.sqrt(n * (n + 1) / 12 * (1 / sizes[m] + 1 / sizes[j]))
                    for m in range(i, j)
                )
        return result

    np.random.seed(seed)
    observed = statistics(values)
    exceedances = sum(
        statistics(np.random.permutation(values)) >= observed - 1e-9 for _ in range(permutations)
    )
    upper = np.triu_indices(4, 1)
    expected = (exceedances[upper] + 1) / (permutations + 1)

    np.random.seed(seed)
    actual = sp.posthoc_npm_test(
        np.split(values, bounds), alternative=alternative, nperm=permutations
    ).to_numpy()

    np.testing.assert_allclose(actual[upper], expected)
    np.testing.assert_allclose(actual, actual.T)


@pytest.mark.parametrize(
    ("function", "kwargs"), [case for case in BLOCK_POSTHOCS if case[0] is not sp.posthoc_durbin]
)
def test_block_with_a_repeated_and_a_missing_treatment_is_incomplete(function, kwargs):
    wide = pd.DataFrame(BLOCK_VALUES, columns=LABELS).rename_axis("block").reset_index()
    complete = wide.melt("block", var_name="group", value_name="value")
    repeated = pd.DataFrame({"block": 9, "group": ["z", "z", "a"], "value": [1.0, 9.0, 5.0]})
    columns = {
        "melted": True,
        "y_col": "value",
        "group_col": "group",
        "block_col": "block",
        "block_id_col": "block",
    }

    expected = function(complete, **columns, **kwargs)
    actual = function(pd.concat([complete, repeated]), **columns, **kwargs)

    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("function", [sp.test_durbin, sp.posthoc_durbin])
def test_durbin_rejects_repeated_treatments_in_an_otherwise_balanced_design(function):
    data = pd.DataFrame(
        {"block": [0, 0, 1, 1], "group": ["a", "a", "b", "b"], "value": [1.0, 2.0, 3.0, 4.0]}
    )

    with pytest.raises(ValueError, match="balanced incomplete block design"):
        function(
            data,
            melted=True,
            y_col="value",
            group_col="group",
            block_col="block",
            block_id_col="block",
        )
