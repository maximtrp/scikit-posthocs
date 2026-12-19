"""Group labels identify samples; tuple components must never become indexers."""

import inspect
import itertools
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import scikit_posthocs as sp
from tests._adjustment_reference import reference_adjustment


@pytest.fixture
def seeded_dunnett(monkeypatch):
    original = stats.dunnett
    key = "rng" if "rng" in inspect.signature(original).parameters else "random_state"

    def seeded(*samples, **kwargs):
        return original(*samples, **kwargs, **{key: np.random.default_rng(731)})

    monkeypatch.setattr(stats, "dunnett", seeded)
    return seeded


def frame(labels, samples, categorical=False, missing=False):
    data = pd.DataFrame(
        {
            "value": [float(v) for sample in samples for v in sample],
            "group": pd.Series(
                [label for label, sample in zip(labels, samples) for _ in sample], dtype=object
            ),
        }
    )
    if missing:
        data.loc[len(data)] = [np.nan, labels[0]]
        data.loc[len(data)] = [123.0, None]
    if categorical:
        data["group"] = pd.Categorical(
            data["group"], categories=[labels[2], labels[0], labels[1], "unused"], ordered=True
        )
    data.index = [i // 2 for i in range(len(data))]
    return data


def membership(data, order):
    # Python scalar equality on original rows is independent of pandas factorization.
    def valid(value, group):
        return pd.notna(value) and not (
            group is None or isinstance(group, float) and np.isnan(group)
        )

    rows = [
        [
            i
            for i, (value, group) in enumerate(zip(data["value"], data["group"]))
            if valid(value, group) and group == label
        ]
        for label in order
    ]
    flattened = [i for group in rows for i in group]
    valid = [
        i
        for i, (value, group) in enumerate(zip(data["value"], data["group"]))
        if valid(value, group)
    ]
    assert sorted(flattened) == valid
    assert len(flattened) == len(set(flattened))
    return [data["value"].iloc[group].to_numpy() for group in rows]


CASES = [
    (sp.posthoc_dunnett, {"to_matrix": False}),
    (sp.posthoc_dunnett, {"to_matrix": True}),
    (sp.posthoc_steel, {"to_matrix": False}),
    (sp.posthoc_steel, {"to_matrix": True}),
    (sp.posthoc_npm_test, {"nperm": 19, "alternative": "greater"}),
    (sp.posthoc_npm_test, {"nperm": 19, "alternative": "less"}),
    (sp.test_mackwolfe, {"p": 1}),
    (sp.test_mackwolfe, {"n_perm": 19}),
    (sp.test_osrt, {"alternative": "greater"}),
    (sp.test_osrt, {"alternative": "less"}),
]


def paired(function, data, options):
    np.random.seed(20261218)
    result = function(data, val_col="value", group_col="group", **options)
    return result, np.random.get_state()


def assert_state_equal(left, right):
    assert left[0] == right[0]
    np.testing.assert_array_equal(left[1], right[1])
    assert left[2:] == right[2:]


@pytest.mark.parametrize("function,options", CASES)
def test_two_element_labels_match_scalar(function, options, seeded_dunnett):
    # Safe RED: two-element tuples fail before uninitialized NPM codes can be used.
    samples = [[1.0, 2, 3, 5], [2.0, 4, 5, 8], [3.0, 4, 7, 9]]
    outputs = []
    for labels in [[0, 1, 2], [("g", 0), ("g", 1), ("g", 2)]]:
        kwargs = dict(options)
        if function in [sp.posthoc_dunnett, sp.posthoc_steel]:
            kwargs["control"] = labels[0]
        outputs.append(paired(function, frame(labels, samples), kwargs))
    left, right = outputs
    np.testing.assert_allclose(left[0], right[0], rtol=0, atol=0, equal_nan=True)
    assert_state_equal(left[1], right[1])


@pytest.mark.parametrize("function,options", CASES)
def test_mixed_plain_labels_preserve_partition(function, options, seeded_dunnett):
    labels = [("control",), "control", "('control',)"]
    # pandas' existing many-to-one aggregation orders strings before tuple objects.
    scalar_labels = [2, 1, 0]
    results = []
    for group_labels in [scalar_labels, labels]:
        kwargs = dict(options, sort=False)
        if function in [sp.posthoc_dunnett, sp.posthoc_steel]:
            kwargs["control"] = group_labels[0]
        results.append(paired(function, frame(group_labels, SAMPLES), kwargs))
    np.testing.assert_allclose(results[0][0], results[1][0], rtol=0, atol=0, equal_nan=True)
    assert_state_equal(results[0][1], results[1][1])
    actual = results[1][0]
    if isinstance(actual, pd.DataFrame):
        assert actual.index.tolist() == actual.columns.tolist() == labels
        assert actual.index.nlevels == 1
    elif isinstance(actual, pd.Series):
        assert actual.index.tolist() == [(labels[0], labels[2]), (labels[0], labels[1])]
        assert actual.index.nlevels == 2


LABELS = [
    pytest.param([("z", 2), ("a", 0), ("m", 1)], False, id="two"),
    pytest.param([("z",), ("a",), ("m",)], False, id="one"),
    pytest.param([(), ("a", 0), ("m", 1)], False, id="empty"),
    pytest.param([(("z", 2),), (("a", 0),), (("m", 1),)], False, id="nested"),
    pytest.param([("control",), "control", "('control',)"], True, id="distinct-mixed"),
    pytest.param(["z", "a", "m"], False, id="strings"),
    pytest.param([20, 0, 10], False, id="integers"),
]
SAMPLES = [[1.0, 1, 4], [9.0, 10, 13, 14], [3.0, 4, 4, 6, 8]]


@pytest.mark.parametrize("labels,categorical", LABELS)
@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("control_position", [0, 1, 2])
@pytest.mark.parametrize("to_matrix", [False, True])
@pytest.mark.parametrize("function", [sp.posthoc_dunnett, sp.posthoc_steel])
def test_control_samples_and_output_labels(
    monkeypatch, labels, categorical, sort, control_position, to_matrix, function
):
    # The many-to-one APIs retain missing group labels on matrix axes in the base.
    # Use a missing observation here; missing groups are covered by ordered methods.
    data = frame(labels, SAMPLES, categorical, missing=True).iloc[:-1].copy()
    original = data.copy(deep=True)
    control = labels[control_position]
    samples = membership(data.sort_values("group") if sort else data, labels)
    aggregate_order = [labels[2], labels[0], labels[1]] if categorical else sorted(labels)
    treatments = [label for label in aggregate_order if label != control]
    calls = []

    def dunnett(*actual, control, alternative):
        np.testing.assert_array_equal(control, samples[control_position])
        assert alternative == "less"
        assert len(actual) == len(treatments)
        for values, label in zip(actual, treatments):
            np.testing.assert_array_equal(values, samples[labels.index(label)])
        calls.append(True)
        return SimpleNamespace(pvalue=np.array([0.13, 0.47]))

    monkeypatch.setattr(stats, "dunnett", dunnett)
    kwargs = {"p_adjust": "holm"} if function is sp.posthoc_steel else {}
    actual = function(
        data,
        val_col="value",
        group_col="group",
        control=control,
        alternative="less",
        sort=sort,
        to_matrix=to_matrix,
        **kwargs,
    )
    if function is sp.posthoc_dunnett:
        assert calls == [True]
        pvalues = [0.13, 0.47]
    else:
        pvalues = reference_adjustment(
            [
                stats.mannwhitneyu(
                    samples[labels.index(t)], samples[control_position], alternative="less"
                ).pvalue
                for t in treatments
            ],
            "holm",
        )
    if to_matrix:
        order = aggregate_order if sort else labels
        assert actual.index.tolist() == order
        assert actual.columns.tolist() == order
        assert actual.index.nlevels == actual.columns.nlevels == 1
        expected = np.full((3, 3), np.nan)
        np.fill_diagonal(expected, 1.0)
        for treatment, pvalue in zip(treatments, pvalues):
            i, j = order.index(control), order.index(treatment)
            expected[i, j] = expected[j, i] = pvalue
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14, equal_nan=True)
    else:
        assert isinstance(actual.index, pd.MultiIndex)
        assert actual.index.nlevels == 2
        assert actual.index.tolist() == [(control, treatment) for treatment in treatments]
        np.testing.assert_allclose(actual, pvalues, rtol=1e-12, atol=1e-14)
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("function", [sp.posthoc_dunnett, sp.posthoc_steel])
def test_absent_tuple_control_remains_key_error(function):
    data = frame([("z",), (), (("a", 0),)], SAMPLES)
    with pytest.raises(KeyError):
        function(data, val_col="value", group_col="group", control=("absent",))


@pytest.mark.parametrize("labels,categorical", LABELS)
@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("function,options", CASES[4:])
def test_ordered_methods_preserve_partition_and_random_draws(
    monkeypatch, labels, categorical, sort, function, options
):
    data = frame(labels, SAMPLES, categorical, missing=True)
    original = data.copy(deep=True)
    order = (
        ([labels[2], labels[0], labels[1]] if categorical else sorted(labels)) if sort else labels
    )
    samples = membership(data, order)
    scalar = data.copy(deep=True)
    scalar["group"] = pd.Series(
        [
            None
            if label is None or isinstance(label, float) and np.isnan(label)
            else order.index(label)
            for label in data["group"]
        ],
        index=data.index,
        dtype=object,
    )
    if categorical:
        scalar["group"] = pd.Categorical(
            scalar["group"],
            categories=[order.index(label) for label in [labels[2], labels[0], labels[1]]] + [3],
            ordered=True,
        )
    elif pd.api.types.is_numeric_dtype(data["group"].dtype):
        # Preserve the sort implementation's treatment of equal numeric keys.
        scalar["group"] = scalar["group"].astype(data["group"].dtype)
    expected, expected_state = paired(function, scalar, dict(options, sort=sort))
    original_factorize = pd.Series.factorize

    def checked_factorize(series, *args, **kwargs):
        codes, uniques = original_factorize(series, *args, **kwargs)
        assert uniques.tolist() == order
        assert len(codes) == sum(map(len, samples))
        assert np.all((codes >= 0) & (codes < 3))
        for label, code in zip(series, codes):
            assert order[code] == label
        return codes, uniques

    monkeypatch.setattr(pd.Series, "factorize", checked_factorize)
    actual, actual_state = paired(function, data, dict(options, sort=sort))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert_state_equal(actual_state, expected_state)
    if function is sp.posthoc_npm_test:
        assert actual.index.tolist() == actual.columns.tolist() == order
        assert actual.index.nlevels == actual.columns.nlevels == 1
    pd.testing.assert_frame_equal(data, original)


def test_exact_moments_and_real_dunnett(seeded_dunnett):
    samples = [[1, 2, 3, 5], [2, 4, 5, 8], [3, 4, 7, 9]]
    means = [sum(map(Fraction, sample)) / len(sample) for sample in samples]
    sse = sum(
        sum((Fraction(v) - mean) ** 2 for v in sample) for sample, mean in zip(samples, means)
    )
    variance = sse / 9
    assert means == [Fraction(11, 4), Fraction(19, 4), Fraction(23, 4)]
    assert sse == Fraction(201, 4) and variance == Fraction(67, 12)
    labels = [("g", 0), ("g", 1), ("g", 2)]
    data = frame(labels, samples)
    pvalue, statistic, df = sp.test_osrt(data, val_col="value", group_col="group")
    assert statistic**2 == pytest.approx(float(Fraction(432, 67)), rel=1e-12, abs=1e-12)
    assert df == 9
    assert pvalue == stats.studentized_range.sf(statistic, 3, 9)
    reference = seeded_dunnett(*samples[1:], control=samples[0])
    expected_statistics = np.array([2, 3]) * np.sqrt(24 / 67)
    np.testing.assert_allclose(reference.statistic, expected_statistics, rtol=1e-12, atol=1e-12)
    actual = sp.posthoc_dunnett(
        data, val_col="value", group_col="group", control=labels[0], to_matrix=False
    )
    np.testing.assert_array_equal(actual, reference.pvalue)


def umbrella_score(values, peak):
    groups = [values[2 * i : 2 * i + 2] for i in range(3)]
    return sum(
        sum(a < b for a in groups[i] for b in groups[j])
        if j <= peak
        else sum(a > b for a in groups[i] for b in groups[j])
        for i in range(3)
        for j in range(i + 1, 3)
        if j <= peak or i >= peak
    )


def test_mackwolfe_tuple_labels_match_enumerated_null_moments(monkeypatch):
    permutations = list(itertools.permutations(range(6)))
    moments = []
    for peak in range(3):
        scores = [umbrella_score(v, peak) for v in permutations]
        mean = Fraction(sum(scores), len(scores))
        variance = sum((Fraction(score) - mean) ** 2 for score in scores) / len(scores)
        moments.append((mean, variance))
    assert moments[1] == (4, Fraction(14, 3))
    values = [0, 1, 4, 5, 2, 3]
    assert umbrella_score(values, 1) == 8
    data = frame([(), ("one",), (("nested", 2),)], [values[i : i + 2] for i in range(0, 6, 2)])
    pvalue, statistic = sp.test_mackwolfe(data, val_col="value", group_col="group", p=1)
    assert statistic > 0
    assert statistic**2 == pytest.approx(24 / 7, rel=1e-12, abs=1e-12)
    assert pvalue == stats.norm.sf(statistic)

    def maximum(v):
        return max(
            (umbrella_score(v, peak) - float(mean)) / np.sqrt(float(variance))
            for peak, (mean, variance) in enumerate(moments)
        )

    # Ties use strict pair counts and the package's untied null normalization.
    values = [0, 1, 1, 3, 2, 2]
    draws = permutations[::41][:17]
    iterator = iter(draws)
    calls = []

    def permute(ranks):
        calls.append(True)
        return np.asarray(ranks)[list(next(iterator))]

    monkeypatch.setattr(np.random, "permutation", permute)
    observed = maximum(values)
    tolerance = 100 * np.finfo(float).eps * abs(observed)
    exceedances = sum(maximum([values[i] for i in draw]) >= observed - tolerance for draw in draws)
    data["value"] = np.array(values, dtype=float)
    result = sp.test_mackwolfe(data, val_col="value", group_col="group", n_perm=len(draws))
    assert result[1] == pytest.approx(observed, rel=1e-12, abs=1e-12)
    assert result[0] == (exceedances + 1) / (len(draws) + 1)
    assert len(calls) == len(draws)
    assert next(iterator, None) is None


@pytest.mark.parametrize("alternative", ["greater", "less"])
def test_npm_tuple_labels_match_pair_midrank_permutations(monkeypatch, alternative):
    values = [0, 1, 1, 3, 2, 2]
    draws = list(itertools.permutations(range(6)))[::41][:17]
    iterator = iter(draws)
    calls = []

    def permute(actual):
        np.testing.assert_array_equal(actual, values)
        calls.append(True)
        return np.asarray(actual)[list(next(iterator))]

    monkeypatch.setattr(np.random, "permutation", permute)

    def statistic(v, i, j):
        ranks = [
            1
            + sum((x > y if alternative == "less" else x < y) for x in v)
            + (sum(x == y for x in v) - 1) / 2
            for y in v
        ]
        means = [sum(ranks[2 * g : 2 * g + 2]) / 2 for g in range(3)]
        return max((means[j] - means[g]) / np.sqrt(3.5) for g in range(i, j))

    expected = np.ones((3, 3))
    for i, j in itertools.combinations(range(3), 2):
        observed = statistic(values, i, j)
        count = sum(statistic([values[k] for k in draw], i, j) >= observed for draw in draws)
        expected[i, j] = expected[j, i] = (count + 1) / (len(draws) + 1)
    data = frame([(), ("one",), (("nested", 2),)], [values[i : i + 2] for i in range(0, 6, 2)])
    actual = sp.posthoc_npm_test(
        data, val_col="value", group_col="group", alternative=alternative, nperm=len(draws)
    )
    np.testing.assert_array_equal(actual, expected)
    assert len(calls) == len(draws)
    assert next(iterator, None) is None
