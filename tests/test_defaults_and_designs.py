"""Documented defaults, tied means and unusual labels or designs that other tests avoid."""

import itertools

import numpy as np
import pandas as pd
import pytest

import scikit_posthocs as sp
from tests import _statistical_references as ref
from tests._input_cases import (
    BLOCK_POSTHOCS as BLOCK_CASES,
)
from tests._input_cases import (
    INDEPENDENT_POSTHOCS,
    LABELS,
    independent_samples,
    long_data,
)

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


@pytest.mark.parametrize(
    ("function", "reference"), [(sp.posthoc_snk, ref.snk), (sp.posthoc_duncan, ref.duncan)]
)
@pytest.mark.parametrize("scale", [1.0, 0.1, 1e6])
def test_tied_means_use_the_most_conservative_order(function, reference, scale):
    # The first three means are equal, but rounding can separate them after scaling.
    samples = [[1, 2, 3, 4, 5], [5, 1, 3], [2, 2, 5, 3], [4, 6, 7], [6, 9, 8, 8]]
    samples = [np.array(sample, dtype=float) for sample in samples]
    orders = list(itertools.permutations(range(5)))
    expected = np.zeros((5, 5))
    for order in orders:
        matrix = reference([samples[i] for i in order])
        position = np.argsort(order)
        expected = np.maximum(expected, matrix[np.ix_(position, position)])

    for order in orders[::17]:
        actual = function([samples[i] * scale for i in order]).to_numpy()

        np.testing.assert_allclose(actual, expected[np.ix_(order, order)], rtol=1e-8)


LABEL_TYPES = {
    "timedelta": pd.to_timedelta([3, 1, 2], unit="D"),
    "datetime": pd.to_datetime(["2024-03-01", "2024-01-01", "2024-02-01"]),
    "zoned": pd.to_datetime(["2024-03-01", "2024-01-01", "2024-02-01"]).tz_localize("UTC"),
    "period": pd.PeriodIndex(["2024-03", "2024-01", "2024-02"], freq="M"),
    "boolean": pd.Index([True, False]),
}


@pytest.mark.parametrize("label_type", LABEL_TYPES)
@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize(
    ("function", "kwargs"),
    [case for case in INDEPENDENT_POSTHOCS if "control" not in case.values[1]],
)
@pytest.mark.filterwarnings("ignore:Sample sizes or standard errors:UserWarning")
def test_independent_posthocs_accept_any_sortable_label(function, kwargs, sort, label_type):
    labels = LABEL_TYPES[label_type]
    names = LABELS[: len(labels)]
    samples = independent_samples()[: len(labels)]
    data = long_data(samples, names)
    options = {"val_col": "value", "group_col": "group", "sort": sort, **kwargs}
    expected = function(data, **options)
    relabeled = data.assign(group=data["group"].map(dict(zip(names, labels))))

    actual = function(relabeled, **options)

    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=1e-10)
    ordered = sorted(labels) if sort else list(labels)
    assert list(pd.Index(actual.index)) == ordered


@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize(("function", "kwargs"), BLOCK_CASES)
def test_block_posthocs_accept_timedelta_labels(function, kwargs, sort):
    labels = LABEL_TYPES["timedelta"]
    if "control" in kwargs:
        kwargs = {**kwargs, "control": labels[0]}
    wide = pd.DataFrame(BLOCK_VALUES, columns=labels)
    expected = function(
        BLOCK_VALUES, **{**kwargs, **({"control": 0} if "control" in kwargs else {})}
    ).to_numpy()
    long = wide.rename_axis("block").reset_index()
    long = pd.DataFrame(
        {
            "block": np.tile(long["block"], 3),
            "group": labels.repeat(len(BLOCK_VALUES)),
            "value": BLOCK_VALUES.T.ravel(),
        }
    )
    columns = {"y_col": "value", "group_col": "group", "block_col": "block"}

    for data, options in [(wide, {}), (long, {**columns, "block_id_col": "block", "melted": True})]:
        actual = function(data, sort=sort, **options, **kwargs)

        order = np.argsort(labels) if sort else np.arange(3)
        np.testing.assert_allclose(actual.to_numpy(dtype=float), expected[np.ix_(order, order)])


@pytest.mark.parametrize("dtype", ["UInt64", "uint64"])
@pytest.mark.parametrize("dist", ["t", "normal"])
def test_quade_orders_unsigned_block_ranges_exactly(dtype, dist):
    # The ranges differ by one, far beyond the integers a float can represent.
    top = 2**63
    values = np.array(
        [[0, 5, top + 3], [top + 1, 0, 7], [9, top + 2, 0], [0, top, 1]], dtype="uint64"
    )
    ranks, weights = ref.block_ranks(values), np.array([4.0, 2.0, 3.0, 1.0])
    # Small values with the same ranks within blocks and the same order of ranges.
    small = ranks * weights[:, None]
    expected = (ref.quade_t if dist == "t" else ref.quade_normal)(small)
    wide = pd.DataFrame(values).rename_axis("block").reset_index()
    long = wide.melt("block", var_name="group", value_name="value")
    long["value"] = long["value"].astype(dtype)

    actual = sp.posthoc_quade(
        long,
        dist=dist,
        melted=True,
        y_col="value",
        group_col="group",
        block_col="block",
        block_id_col="block",
    )

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(("function", "kwargs"), BLOCK_CASES)
def test_block_posthocs_accept_categorical_blocks(function, kwargs):
    wide = pd.DataFrame(BLOCK_VALUES, columns=LABELS[:3]).rename_axis("block").reset_index()
    data = wide.melt("block", var_name="group", value_name="value")
    if "control" in kwargs:
        kwargs = {**kwargs, "control": LABELS[0]}
    options = {"y_col": "value", "group_col": "group", "block_col": "block", "melted": True}
    options = {**options, "block_id_col": "block", **kwargs}
    expected = function(data, **options)

    actual = function(data.assign(block=pd.Categorical(data["block"])), **options)

    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("peak", [-1, 3])
def test_mackwolfe_rejects_peaks_just_outside_the_groups(peak):
    with pytest.raises(ValueError, match="p must be between 0 and 2"):
        sp.test_mackwolfe([[1, 2], [3, 4], [5, 6]], p=peak)


@pytest.mark.parametrize("sort", [False, True])
def test_durbin_sorts_labels_of_incomplete_blocks(sort):
    blocks = [(block, (block + step) % 7) for block in range(7) for step in (0, 1, 3)]
    data = pd.DataFrame(blocks, columns=["block", "group"])
    data["value"] = np.random.default_rng(5).normal(size=len(data))
    columns = {"y_col": "value", "group_col": "group", "block_col": "block"}

    actual = sp.posthoc_durbin(data, melted=True, block_id_col="block", sort=sort, **columns)

    expected = list(range(7)) if sort else [0, 1, 3, 2, 4, 5, 6]
    assert list(actual.index) == list(actual.columns) == expected
