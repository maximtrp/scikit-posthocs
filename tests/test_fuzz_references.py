"""Random designs checked against textbook definitions of every method.

Each seed mixes group counts, unequal sizes, ties, scales, label types, dtypes, shuffled rows and
missing values. For a longer search, run: FUZZ_EXAMPLES=500 pytest tests/test_fuzz_references.py
"""

import itertools
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import scikit_posthocs as sp
from tests import _statistical_references as ref
from tests._adjustment_reference import DEFINITIONS, reference_adjustment

SEEDS = range(int(os.environ.get("FUZZ_EXAMPLES", "8")))
TAILS = {
    "two-sided": lambda z: 2 * stats.norm.sf(abs(z)),
    "greater": stats.norm.sf,
    "less": stats.norm.cdf,
}
COLUMNS = {"val_col": "value", "group_col": "group"}
MELTED = {
    "melted": True,
    "y_col": "value",
    "group_col": "group",
    "block_col": "block",
    "block_id_col": "block",
}

ADJUSTABLE = [
    (sp.posthoc_conover, {}, ref.conover),
    (sp.posthoc_dunn, {}, ref.dunn),
    (sp.posthoc_vanwaerden, {}, ref.vanwaerden),
    (sp.posthoc_lsd, {}, ref.lsd),
    (sp.posthoc_median, {}, ref.median),
    (sp.posthoc_mannwhitney, {}, ref.mannwhitney),
    (sp.posthoc_ttest, {}, ref.student),
    (sp.posthoc_ttest, {"equal_var": False}, ref.welch_t),
    (sp.posthoc_ttest, {"pool_sd": True}, ref.lsd),
]
SIMULTANEOUS = [
    (sp.posthoc_nemenyi, {}, ref.nemenyi),
    (sp.posthoc_nemenyi, {"dist": "tukey"}, ref.nemenyi_tukey),
    (sp.posthoc_dscf, {}, ref.dscf),
    (sp.posthoc_dunnett_t3, {}, ref.dunnett_t3),
    (sp.posthoc_tamhane, {}, ref.tamhane),
    (sp.posthoc_tamhane, {"welch": False}, ref.tamhane_pooled_df),
    (sp.posthoc_games_howell, {}, ref.games_howell),
    (sp.posthoc_scheffe, {}, ref.scheffe),
    (sp.posthoc_tukey, {}, ref.tukey),
    (sp.posthoc_tukey_hsd, {}, ref.tukey),
    (sp.posthoc_snk, {}, ref.snk),
    (sp.posthoc_duncan, {}, ref.duncan),
]
KEEPS_MISSING = {sp.posthoc_mannwhitney, sp.posthoc_ttest, sp.posthoc_tukey_hsd}
BLOCK_ADJUSTABLE = [
    (sp.posthoc_siegel_friedman, {}, ref.siegel_friedman),
    (sp.posthoc_conover_friedman, {}, ref.conover_friedman),
    (sp.posthoc_durbin, {}, ref.conover_friedman),
    (sp.posthoc_quade, {}, ref.quade_t),
    (sp.posthoc_quade, {"dist": "normal"}, ref.quade_normal),
]
BLOCK_SIMULTANEOUS = [
    (sp.posthoc_nemenyi_friedman, {}, ref.nemenyi_friedman),
    (sp.posthoc_miller_friedman, {}, ref.miller_friedman),
    (
        sp.posthoc_conover_friedman,
        {"p_adjust": "single-step"},
        ref.conover_friedman_single_step,
    ),
]


def parameters(cases):
    return [
        pytest.param(*case, id="-".join([case[0].__name__, *map(str, case[1].values())]))
        for case in cases
    ]


def random_labels(rng, k):
    order = rng.permutation(k)
    kind = rng.choice(["text", "integer", "float", "date", "categorical"])
    if kind == "integer":
        return [int(i) - 1 for i in order], None
    if kind == "float":
        return [i + 0.5 for i in order], None
    if kind == "date":
        return list(pd.Timestamp("2024-01-31") + pd.to_timedelta(order, unit="D")), None
    labels = [f"group-{i}" for i in order]
    return labels, sorted(labels, reverse=True) if kind == "categorical" else None


def random_samples(rng, sizes):
    """Draw groups that vary and have distinct means, so every method is well defined."""
    rounding, scale = rng.choice([0, 1, 15]), rng.choice([1e-6, 1.0, 1e6])
    spread = rng.uniform(1, 3, size=len(sizes))
    while True:
        samples = [
            rng.normal(i * rng.random(), s, n) for i, (s, n) in enumerate(zip(spread, sizes))
        ]
        samples = [np.round(sample, rounding) for sample in samples]
        means = np.sort([sample.mean() for sample in samples])
        if min(map(np.ptp, samples)) > 0 and np.diff(means).min() > 1e-9:
            return samples if rounding == 0 else [sample * scale for sample in samples]


def independent_design(seed, missing=False):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 7))
    samples = random_samples(rng, rng.integers(2, 12, size=k))
    labels, categories = random_labels(rng, k)
    data = pd.DataFrame(
        [(value, label) for label, sample in zip(labels, samples) for value in sample],
        columns=["value", "group"],
    ).sample(frac=1, random_state=seed)
    if missing and rng.random() < 0.5:
        data = pd.concat([data, pd.DataFrame({"value": np.nan, "group": labels})])
    data.index = rng.integers(0, 3, size=len(data))
    data["value"] = data["value"].astype(str(rng.choice(["float64", "Float64", "object"])))
    if categories:
        data["group"] = pd.Categorical(data["group"], [*categories, "unused"], ordered=True)
    sort = bool(rng.integers(2))
    ordered = (categories or sorted(labels)) if sort else list(data["group"].unique())
    return SimpleNamespace(
        rng=rng, samples=samples, labels=labels, data=data, sort=sort, ordered=ordered
    )


def block_design(seed):
    rng = np.random.default_rng(seed)
    n, k = rng.integers(3, 12), int(rng.integers(2, 7))
    values = rng.normal(size=(n, k)) + rng.random() * np.arange(k)
    if rng.random() < 0.5:
        values = np.round(values)
        values[0, :2] = [0, 1]
        values[1, :2] = [1, 0]
    labels, _ = random_labels(rng, k)
    return rng, values, labels, bool(rng.integers(2))


def block_input(rng, values, labels):
    """Return one input form and the group order it implies."""
    wide = pd.DataFrame(values, columns=labels)
    form = rng.choice(["array", "wide", "nullable", "melted"])
    if form == "array":
        return values.copy(), {}, list(range(len(labels)))
    if form != "melted":
        return wide if form == "wide" else wide.astype("Float64"), {}, labels
    wide.index.name = "block"
    long = wide.reset_index().melt(id_vars="block", var_name="group", value_name="value")
    long = long.iloc[rng.permutation(len(long))]
    return long, MELTED, list(long["group"].unique())


def random_adjustment(rng, matrix):
    method = str(rng.choice(list(DEFINITIONS)))
    upper = np.triu_indices(len(matrix), 1)
    adjusted = np.eye(len(matrix))
    adjusted[upper] = reference_adjustment(matrix[upper], method)
    adjusted.T[upper] = adjusted[upper]
    return method, adjusted


def assert_result(actual, expected, labels, ordered):
    assert list(actual.index) == ordered
    assert list(actual.columns) == ordered
    position = [labels.index(label) for label in ordered]
    np.testing.assert_allclose(
        actual.to_numpy(dtype=float), expected[np.ix_(position, position)], rtol=1e-6, atol=1e-10
    )


def assert_unchanged(data, original):
    if isinstance(data, pd.DataFrame):
        pd.testing.assert_frame_equal(data, original)
    else:
        np.testing.assert_array_equal(data, original)


def check_independent(function, kwargs, reference, seed, adjust):
    design = independent_design(seed, missing=function not in KEEPS_MISSING)
    expected = reference(design.samples)
    if adjust:
        method, expected = random_adjustment(design.rng, expected)
        kwargs = {**kwargs, "p_adjust": method}
    original = design.data.copy(deep=True)

    actual = function(design.data, sort=design.sort, **COLUMNS, **kwargs)

    assert_result(actual, expected, design.labels, design.ordered)
    assert_unchanged(design.data, original)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(("function", "kwargs", "reference"), parameters(ADJUSTABLE))
@pytest.mark.parametrize("adjust", [False, True])
def test_adjustable_posthocs_match_definitions(function, kwargs, reference, seed, adjust):
    check_independent(function, kwargs, reference, seed, adjust)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(("function", "kwargs", "reference"), parameters(SIMULTANEOUS))
@pytest.mark.filterwarnings("ignore:Ties are present:UserWarning")
@pytest.mark.filterwarnings("ignore:Sample sizes or standard errors:UserWarning")
def test_simultaneous_posthocs_match_definitions(function, kwargs, reference, seed):
    check_independent(function, kwargs, reference, seed, adjust=False)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(
    ("function", "kwargs", "reference"), parameters(BLOCK_ADJUSTABLE + BLOCK_SIMULTANEOUS)
)
def test_block_posthocs_match_definitions(function, kwargs, reference, seed):
    rng, values, labels, sort = block_design(seed)
    expected = reference(values)
    if "p_adjust" not in kwargs and function not in {
        sp.posthoc_nemenyi_friedman,
        sp.posthoc_miller_friedman,
    }:
        method, expected = random_adjustment(rng, expected)
        kwargs = {**kwargs, "p_adjust": method}
    data, columns, ordered = block_input(rng, values, labels)
    if isinstance(data, np.ndarray):
        labels = ordered
    original = data.copy()

    actual = function(data, sort=sort, **columns, **kwargs)

    # A wide or array input keeps its column order unless it is sorted.
    assert_result(actual, expected, labels, sorted(labels) if sort else ordered)
    assert_unchanged(data, original)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("alternative", TAILS)
def test_many_to_one_posthocs_match_definitions(seed, alternative):
    design = independent_design(seed)
    control = int(design.rng.integers(len(design.labels)))
    treatments = [i for i in range(len(design.labels)) if i != control]
    expected = [
        stats.mannwhitneyu(
            design.samples[i], design.samples[control], alternative=alternative
        ).pvalue
        for i in treatments
    ]

    actual = sp.posthoc_steel(
        design.data,
        control=design.labels[control],
        alternative=alternative,
        sort=design.sort,
        **COLUMNS,
    )

    row = actual.loc[design.labels[control], [design.labels[i] for i in treatments]]
    np.testing.assert_allclose(row.astype(float), expected)

    rng, values, labels, sort = block_design(seed)
    n, k = values.shape
    control = int(rng.integers(k))
    means = ref.block_ranks(values).mean(axis=0)
    z = (means - means[control]) / np.sqrt(k * (k + 1) / (6 * n))
    data, columns, _ = block_input(rng, values, labels)
    if isinstance(data, np.ndarray):
        labels = list(range(k))

    actual = sp.posthoc_demsar(
        data, control=labels[control], alternative=alternative, sort=sort, **columns
    )

    treatments = [i for i in range(k) if i != control]
    row = actual.loc[labels[control], [labels[i] for i in treatments]]
    np.testing.assert_allclose(row.astype(float), TAILS[alternative](z[treatments]), atol=1e-14)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("alternative", ["greater", "less"])
def test_osrt_matches_largest_ordered_contrast(seed, alternative):
    design = independent_design(seed, missing=True)
    samples = [design.samples[design.labels.index(label)] for label in design.ordered]
    k, sign = len(samples), 1 if alternative == "greater" else -1
    variance, df = ref.within_variance(samples)
    statistic = max(
        sign
        * (samples[j].mean() - samples[i].mean())
        / np.sqrt(variance / 2 * (1 / len(samples[i]) + 1 / len(samples[j])))
        for i, j in itertools.combinations(range(k), 2)
    )

    actual = sp.test_osrt(design.data, sort=design.sort, alternative=alternative, **COLUMNS)

    np.testing.assert_allclose(actual[1:], [statistic, df], rtol=1e-6, atol=1e-10)
    expected = ref.ordered_range_sf(statistic, [len(sample) for sample in samples], df)
    np.testing.assert_allclose(actual[0], expected, atol=5e-3)


@pytest.mark.parametrize("seed", SEEDS)
def test_mackwolfe_known_peak_matches_exact_null_moments(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 6))
    peak = int(rng.integers(k))
    samples = [rng.normal(size=n) for n in rng.integers(1, 7, size=k)]
    values, group = np.concatenate(samples), np.repeat(np.arange(k), [len(s) for s in samples])
    # Pairs that should increase: rising up to the peak, falling after it.
    rising = (group[:, None] < group) & (group <= peak)
    falling = (group < group[:, None]) & (group >= peak)
    counted = (rising | falling).astype(int)
    statistic = np.sum(counted * (values[:, None] < values))
    # For a uniform permutation, the signs of x_b - x_a have covariance 1/3 across pairs
    # that share an element, so the pair count has a closed-form exact variance.
    signed = counted - counted.T
    variance = ((signed**2).sum() / 2 + (signed.sum(axis=1) ** 2).sum()) / 12
    z = (statistic - counted.sum() / 2) / np.sqrt(variance)

    actual = sp.test_mackwolfe(samples, p=peak)

    np.testing.assert_allclose(actual, [stats.norm.sf(z), z], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("seed", SEEDS)
def test_friedman_type_omnibus_matches_scipy(seed):
    rng, values, labels, sort = block_design(seed)
    if values.shape[1] < 3:
        values = np.column_stack([values, values.sum(axis=1)])
        labels = ["a", "b", "c"]
    data, columns, _ = block_input(rng, values, labels)

    pvalue, statistic, df = sp.test_durbin(data, sort=sort, **columns)

    expected = stats.friedmanchisquare(*values.T)
    np.testing.assert_allclose([pvalue, statistic], [expected.pvalue, expected.statistic])
    assert df == values.shape[1] - 1


@pytest.mark.parametrize("seed", SEEDS)
def test_durbin_incomplete_blocks_match_least_squares(seed):
    rng = np.random.default_rng(seed)
    t = int(rng.integers(3, 7))
    size = int(rng.integers(2, t))
    blocks = list(itertools.combinations(range(t), size))
    ranks = np.array([rng.permutation(size) + 1.0 for _ in blocks])
    data = pd.DataFrame(
        [
            (value * 10, f"group-{group}", block)
            for block, groups in enumerate(blocks)
            for group, value in zip(groups, ranks[block])
        ],
        columns=["value", "group", "block"],
    )
    treatment = np.concatenate([np.eye(t)[list(groups)] for groups in blocks])
    design = np.hstack([treatment, np.repeat(np.eye(len(blocks)), size, axis=0)])
    inverse = np.linalg.pinv(design)
    effects = inverse @ ranks.ravel()
    df = ranks.size - t - len(blocks) + 1
    error = np.sum((ranks.ravel() - design @ effects) ** 2) / df
    covariance = inverse @ inverse.T
    # Conover's contrast uses rank totals without the efficiency factor of the design.
    efficiency = t * (size - 1) / (size * (t - 1))

    def pvalue(i, j):
        scale = covariance[i, i] + covariance[j, j] - 2 * covariance[i, j]
        t_value = abs(effects[i] - effects[j]) / np.sqrt(error * scale)
        return 2 * stats.t.sf(t_value * np.sqrt(efficiency), df)

    labels = [f"group-{i}" for i in range(t)]
    shuffled = data.sample(frac=1, random_state=seed)

    actual = sp.posthoc_durbin(shuffled, **MELTED)

    np.testing.assert_allclose(actual.loc[labels, labels], ref.pairwise(t, pvalue), rtol=1e-8)


SEPARABLE = [
    (sp.posthoc_conover, {}),
    (sp.posthoc_vanwaerden, {}),
    (sp.posthoc_lsd, {}),
    (sp.posthoc_tukey, {}),
    (sp.posthoc_scheffe, {}),
]
SEPARABLE_BLOCKS = [
    (sp.posthoc_conover_friedman, {}),
    (sp.posthoc_conover_friedman, {"p_adjust": "single-step"}),
    (sp.posthoc_durbin, {}),
    (sp.posthoc_quade, {}),
]


@pytest.mark.parametrize(("function", "kwargs"), SEPARABLE)
@pytest.mark.parametrize("k", [2, 3, 5])
@pytest.mark.parametrize("n", [3, 12, 15])
@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_groups_without_spread_are_fully_separated(function, kwargs, k, n):
    samples = [[float(i)] * (n + i % 3) for i in range(k)]

    actual = function(samples, **kwargs)

    np.testing.assert_allclose(actual, np.eye(k), atol=1e-12)


@pytest.mark.parametrize(("function", "kwargs"), SEPARABLE_BLOCKS)
@pytest.mark.parametrize("melted", [False, True])
@pytest.mark.parametrize(("n", "k"), [(2, 4), (5, 4), (10, 4), (15, 5)])
def test_blocks_in_perfect_agreement_are_fully_separated(function, kwargs, melted, n, k):
    values = np.tile(np.arange(k, dtype=float), (n, 1))
    tied = np.column_stack([values[:, 0], values])
    expected = np.eye(k + 1)
    expected[0, 1] = expected[1, 0] = 1
    for data, reference in [(values, np.eye(k)), (tied, expected)]:
        columns = {}
        if melted:
            wide = pd.DataFrame(data).rename_axis("block").reset_index()
            data, columns = wide.melt("block", var_name="group", value_name="value"), MELTED

        actual = function(data, **columns, **kwargs)

        np.testing.assert_allclose(actual, reference, atol=1e-12)
