"""Quade weights must preserve overflowing finite ranges without rescaling input."""

import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import scikit_posthocs as sp
from scikit_posthocs import _posthocs

X = np.array([[2, 2, 1], [1, -1, 1], [3, -3, 0], [3, 0, -2], [1, -1, 3], [2, 0, -3]], float)
# Independent Fraction scores and mpmath beta/erfc tails at 80 and 120 digits.
REFERENCE = {
    "t": [
        0.039714293213433775419633021211,
        0.077196175519436710164157544801,
        0.701909591588490565108895330208,
    ],
    "normal": [
        0.043290199803787955389489066509,
        0.092165692228022705047214818093,
        0.736255207644077266868135190037,
    ],
}


def rational(value):
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value))
    return Fraction(*value.as_integer_ratio())


def average_ranks(values):
    # Pair counts are independent of the production sort and comparison keys.
    return [
        Fraction(1) + sum(v < x for v in values) + Fraction(sum(v == x for v in values) - 1, 2)
        for x in values
    ]


def expected_matrix(values, dist):
    rows = [[rational(x) for x in row] for row in values]
    weights = average_ranks([max(row) - min(row) for row in rows])
    b, k = values.shape
    scores = [
        [q * (r - Fraction(k + 1, 2)) for r in average_ranks(row)] for q, row in zip(weights, rows)
    ]
    total = sum(x * x for row in scores for x in row)
    sums = [sum(row[j] for row in scores) for j in range(k)]
    variance = (
        2 * total / (k - 1)
        if dist == "normal"
        else 2 * (b * total - sum(x * x for x in sums)) / ((b - 1) * (k - 1))
    )
    result = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            statistic = float(abs(sums[i] - sums[j])) / np.sqrt(float(variance))
            p = 2 * (
                stats.norm.sf(statistic)
                if dist == "normal"
                else stats.t.sf(statistic, (b - 1) * (k - 1))
            )
            result[i, j] = result[j, i] = p
    return result


def as_input(values, form):
    if form == "array":
        return values.copy(), {}
    if form == "list":
        return values.tolist(), {}
    wide = pd.DataFrame(values)
    if form == "nullable":
        return wide.astype("Float64"), {}
    if form == "wide":
        return wide, {}
    long = (
        wide.rename_axis("block")
        .reset_index()
        .melt(id_vars="block", var_name="treatment", value_name="value")
    )
    return long, {
        "y_col": "value",
        "group_col": "treatment",
        "block_col": "block",
        "block_id_col": "block",
        "melted": True,
    }


@pytest.mark.parametrize("form", ["array", "list", "wide", "melted", "nullable"])
@pytest.mark.parametrize("dist", ["t", "normal"])
@pytest.mark.parametrize("adjust", [None, "holm", "bonferroni"])
def test_exact_scale_recovers_full_reference(form, dist, adjust):
    scaled = np.ldexp(X, 1022)
    assert np.isfinite(scaled).all()
    assert all(rational(y) == rational(x) * 2**1022 for x, y in zip(X.flat, scaled.flat))
    data, kwargs = as_input(scaled, form)
    original = data.copy(deep=True) if isinstance(data, pd.DataFrame) else np.asarray(data).copy()
    expected = np.eye(3)
    tails = np.array(REFERENCE[dist])
    if adjust == "bonferroni":
        tails = np.minimum(3 * tails, 1)
    elif adjust == "holm":
        order = np.argsort(tails)
        tails[order] = np.minimum(np.maximum.accumulate(tails[order] * [3, 2, 1]), 1)
    first, second = np.triu_indices(3, 1)
    expected[first, second] = expected[second, first] = tails
    before_errors, before_filters = np.geterr(), list(warnings.filters)
    with np.errstate(over="raise", invalid="raise"):
        actual = sp.posthoc_quade(data, dist=dist, p_adjust=adjust, **kwargs)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0)
    np.testing.assert_array_equal(actual, actual.T)
    np.testing.assert_array_equal(actual.index, [0, 1, 2])
    np.testing.assert_array_equal(actual.columns, [0, 1, 2])
    if adjust is None:
        assert actual.iloc[0, 1] < 0.05
    if isinstance(data, pd.DataFrame):
        pd.testing.assert_frame_equal(data, original, check_exact=True)
    else:
        np.testing.assert_array_equal(data, original)
    assert np.geterr() == before_errors
    assert warnings.filters == before_filters


def adversarial_cases():
    maximum = np.finfo(float).max
    neighbor = np.nextafter(maximum, 0.0)
    tiny = np.nextafter(0.0, 1.0)
    return [
        pytest.param(
            np.array(
                [[0.0, 0.0, 0.0], [0.0, tiny, 0.0], [0.0, 2 * tiny, 0.0], [-maximum, 0.0, maximum]]
            ),
            id="subnormals",
        ),
        pytest.param(
            np.array(
                [
                    [-neighbor, 0.0, maximum],
                    [-neighbor, 0.0, neighbor],
                    [-maximum / 2, maximum / 2, 0.0],
                    [maximum / 4, -maximum / 4, 0.0],
                ]
            ),
            id="adjacent-large",
        ),
        pytest.param(
            np.array(
                [
                    [-np.ldexp(1.0, 1023), 0.0, np.ldexp(3.0, 1022)],
                    [-np.ldexp(3.0, 1022), np.ldexp(1.0, 1023), 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0],
                ]
            ),
            id="true-tie-distinct-endpoints",
        ),
        pytest.param(
            np.array(
                [
                    [-16.015625, 0.0, 65504.0],
                    [-16.03125, 65504.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, -2.0, 0.0],
                ],
                dtype=np.float16,
            ),
            id="fractional-float16",
        ),
    ]


@pytest.mark.parametrize("values", adversarial_cases())
@pytest.mark.parametrize("form", ["array", "melted"])
@pytest.mark.parametrize("dist", ["t", "normal"])
def test_adversarial_ranges_match_rational_scores(values, form, dist):
    data, kwargs = as_input(values, form)
    with np.errstate(over="raise", invalid="raise"):
        actual = sp.posthoc_quade(data, dist=dist, **kwargs)
    np.testing.assert_allclose(actual, expected_matrix(values, dist), rtol=1e-13, atol=0)


@pytest.mark.parametrize(
    "dtype, exponent", [(np.float16, 14), (np.float32, 126), (np.float64, 1022)]
)
@pytest.mark.parametrize("form", ["array", "melted"])
def test_floating_dtypes_keep_their_range_precision(dtype, exponent, form):
    values = np.ldexp(X.astype(dtype), exponent)
    assert np.isfinite(values).all()
    data, kwargs = as_input(values, form)
    with np.errstate(over="raise", invalid="raise"):
        actual = sp.posthoc_quade(data, **kwargs)
    expected = np.eye(3)
    i, j = np.triu_indices(3, 1)
    expected[i, j] = expected[j, i] = REFERENCE["t"]
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
@pytest.mark.parametrize("form", ["array", "melted"])
def test_integer_extremes_and_unit_range_differences_remain_exact(dtype, form):
    limits = np.iinfo(dtype)
    values = np.array(
        [
            [limits.min, 0, limits.max],
            [limits.min, limits.max - 1, 0],
            [limits.min + 1, 0, limits.max],
            [0, 2**53 + 1, 1],
            [2**53, 1, 0],
        ],
        dtype=dtype,
    )
    data, kwargs = as_input(values, form)
    with np.errstate(over="raise", invalid="raise"):
        actual = sp.posthoc_quade(data, **kwargs)
    np.testing.assert_allclose(actual, expected_matrix(values, "t"), rtol=1e-13, atol=0)


@pytest.mark.parametrize(
    "labels",
    [
        [("z", 2), ("a", 1), ("m", 0)],
        pd.CategoricalIndex(["z", "a", "m"], categories=["m", "z", "a"]),
    ],
)
def test_labeled_long_blocks_and_missing_measurements(labels):
    values = np.ldexp(X, 1022)
    data, kwargs = as_input(values, "melted")
    mapping = dict(enumerate(labels))
    data["treatment"] = data["treatment"].map(mapping)
    if isinstance(labels, pd.CategoricalIndex):
        data["treatment"] = pd.Categorical(data["treatment"], categories=labels.categories)
    data["subject"] = data["block"] + 100
    kwargs["block_id_col"] = "subject"
    extra = data.iloc[:2].copy()
    extra["subject"] = 999
    extra["value"] = [np.nan, 1.0]
    data = pd.concat([data, extra], ignore_index=True)
    with np.errstate(over="raise", invalid="raise"):
        actual = sp.posthoc_quade(data, **kwargs)
    assert list(actual.index) == list(labels)
    assert list(actual.columns) == list(labels)
    np.testing.assert_allclose(actual, expected_matrix(X, "t"), rtol=1e-13, atol=0)


def test_longdouble_keys_preserve_precision_without_python_float_cast():
    dtype = np.longdouble
    maximum = np.finfo(dtype).max
    neighbor = np.nextafter(maximum, dtype(0))
    maxima = np.array([maximum, neighbor, maximum / 2], dtype=dtype)
    minima = -maxima
    with np.errstate(over="raise", invalid="raise"):
        weights = _posthocs.__quade_range_ranks(maxima, minima)
    np.testing.assert_array_equal(weights, [3.0, 2.0, 1.0])


@pytest.mark.parametrize("form", ["array", "melted"])
def test_nonfinite_input_ranges_retain_historical_nan_policy(form):
    values = np.array(
        [[np.inf, np.inf, np.inf], [0.0, 1.0, 2.0], [-np.inf, 0.0, 1.0], [2.0, 0.0, 1.0]]
    )
    data, kwargs = as_input(values, form)
    with np.errstate(invalid="ignore"):
        actual = sp.posthoc_quade(data, dist="normal", **kwargs)
    if form == "array":
        assert np.isnan(actual.to_numpy()[np.triu_indices(3, 1)]).all()
    else:
        # NaN range is omitted; the other three ranges rank as 1.5, 3, 1.5.
        scores = np.array([[-1.5, 0.0, 1.5], [-3.0, 0.0, 3.0], [1.5, -1.5, 0.0]])
        sums = scores.sum(axis=0)
        p = 2 * stats.norm.sf(np.abs(sums[:, None] - sums) / np.sqrt(np.sum(scores**2)))
        np.fill_diagonal(p, 1)
        np.testing.assert_array_equal(actual, p)


def test_finite_rounding_ties_are_outside_overflow_scope():
    maximum = np.finfo(float).max
    maxima = np.array([maximum, maximum])
    minima = np.array([0.0, -np.ldexp(1.0, 968)])
    assert rational(maxima[0]) - rational(minima[0]) < rational(maxima[1]) - rational(minima[1])
    np.testing.assert_array_equal(_posthocs.__quade_range_ranks(maxima, minima), [1.5, 1.5])
