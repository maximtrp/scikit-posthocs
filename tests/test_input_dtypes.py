"""The storage type of equal observations must not change a test's result."""

import inspect
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import scikit_posthocs as sp
import scikit_posthocs._posthocs as posthocs
from tests._input_cases import BLOCK_POSTHOCS, INDEPENDENT_POSTHOCS, case

# Values above 127 overflow when uint8 scalars are added without promotion.
SAMPLES = [[202, 206, 208, 212, 218], [204, 210, 214, 216, 220], [201, 205, 213, 219, 225]]
PAIRED = [[3, 10, 22, 31, 45, 18], [12, 25, 28, 40, 41, 9], [20, 33, 11, 47, 50, 30]]
BLOCKS = np.array(
    [[1, 0, 0, 1], [1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 0]]
)
OMNIBUS = [
    case(sp.test_osrt, alternative="greater"),
    case(sp.test_osrt, alternative="less"),
    case(sp.test_mackwolfe, p=1),
    case(sp.test_jonckheere),
    case(sp.test_median),
    case(sp.test_hartley, n_perm=200),
    case(sp.posthoc_npm_test, nperm=50),
    case(sp.posthoc_wilcoxon),
]


@pytest.fixture(autouse=True)
def seeded_dunnett(monkeypatch):
    original = stats.dunnett
    key = "rng" if "rng" in inspect.signature(original).parameters else "random_state"
    monkeypatch.setattr(
        stats,
        "dunnett",
        lambda *args, **kwargs: original(*args, **kwargs, **{key: np.random.default_rng(731)}),
    )


def long_frame(samples, labels=(1, 2, 3), dtype=float, convert=float):
    return pd.DataFrame(
        {
            "value": pd.Series([convert(v) for sample in samples for v in sample], dtype=dtype),
            "group": [label for label, sample in zip(labels, samples) for _ in sample],
        }
    )


def assert_same_result(function, kwargs, data, reference, **columns):
    results = []
    for values in (data, reference):
        np.random.seed(17)
        results.append(function(values, **columns, **kwargs))
    np.testing.assert_allclose(results[0], results[1], rtol=1e-9, atol=1e-13, equal_nan=True)


@pytest.mark.parametrize(
    "function", [sp.posthoc_ttest, sp.posthoc_scheffe, sp.posthoc_games_howell]
)
@pytest.mark.parametrize(
    "dtype,offset", [("float16", 2**10), ("float32", 2**23), ("Float32", 2**23)]
)
def test_low_precision_samples_preserve_group_mean_differences(function, dtype, offset):
    samples = [[0] * 15 + [1], [0] * 9 + [1] * 7]
    data = long_frame(samples, dtype=dtype)
    data["value"] += offset

    assert_same_result(function, {}, data, long_frame(samples), val_col="value", group_col="group")


@pytest.mark.parametrize("function,kwargs", INDEPENDENT_POSTHOCS + OMNIBUS)
@pytest.mark.parametrize("convert", [int, float, Decimal])
def test_numbers_stored_as_objects_match_floats(function, kwargs, convert):
    data = long_frame(SAMPLES, dtype=object, convert=convert)
    original = data.copy(deep=True)

    assert_same_result(
        function, kwargs, data, long_frame(SAMPLES), val_col="value", group_col="group"
    )

    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("function,kwargs", INDEPENDENT_POSTHOCS + OMNIBUS)
@pytest.mark.parametrize("dtypes", [("uint8", "int64", "int64"), ("uint8", "int16", "uint16")])
def test_lists_of_mixed_integer_arrays_match_floats(function, kwargs, dtypes):
    data = [np.array(sample, dtype=dtype) for sample, dtype in zip(SAMPLES, dtypes)]

    assert_same_result(function, kwargs, data, [list(map(float, sample)) for sample in SAMPLES])


@pytest.mark.parametrize("dtype", [bool, "boolean", object])
def test_boolean_dunnett_matches_floats(dtype):
    samples = [[1, 0, 1, 0, 0], [0, 0, 1, 0, 0], [1, 1, 1, 0, 1]]
    data = long_frame(samples, dtype=dtype, convert=bool)
    columns = {"val_col": "value", "group_col": "group"}

    assert_same_result(sp.posthoc_dunnett, {"control": 1}, data, long_frame(samples), **columns)


@pytest.mark.parametrize("function,kwargs", BLOCK_POSTHOCS)
@pytest.mark.parametrize("dtype", [bool, "boolean", object])
def test_boolean_blocks_match_floats(function, kwargs, dtype):
    data = pd.DataFrame(BLOCKS.astype(bool)).astype(dtype)

    assert_same_result(function, kwargs, data, pd.DataFrame(BLOCKS.astype(float)))


@pytest.mark.parametrize(
    "function,kwargs", [*BLOCK_POSTHOCS, case(sp.test_durbin), case(sp.test_page)]
)
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_low_precision_blocks_keep_exact_ranks(function, kwargs, dtype):
    values = np.random.default_rng(5).permutation(48).reshape(12, 4)

    assert_same_result(function, kwargs, values.astype(dtype), values.astype(float))


@pytest.mark.parametrize("method", ["auto", "exact"])
@pytest.mark.parametrize(
    "dtype", ["int8", "int16", "int32", "uint8", "uint16", "uint32", "UInt8", "Int8"]
)
def test_wilcoxon_differences_do_not_wrap(dtype, method):
    bounds = np.iinfo(dtype.lower())
    step = (int(bounds.max) - int(bounds.min)) // 50
    samples = [[int(bounds.min) + value * step for value in sample] for sample in PAIRED]
    data = long_frame(samples, dtype=dtype, convert=int)

    actual = sp.posthoc_wilcoxon(data, val_col="value", group_col="group", method=method)

    for i, j in [(0, 1), (0, 2), (1, 2)]:
        differences = [float(x - y) for x, y in zip(samples[i], samples[j])]
        expected = stats.wilcoxon(differences, method=method).pvalue
        np.testing.assert_allclose(actual.iloc[i, j], expected, rtol=1e-12)


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_wilcoxon_keeps_small_differences_between_large_integers(dtype):
    offset = 2**62
    first = [offset + value for value in (0, 5, 9, 20, 31, 40)]
    second = [offset + value for value in (1, 3, 12, 16, 26, 34)]
    samples = [np.array(sample, dtype=dtype) for sample in (first, second)]

    actual = sp.posthoc_wilcoxon(samples)

    expected = stats.wilcoxon([x - y for x, y in zip(first, second)]).pvalue
    np.testing.assert_allclose(actual.iloc[0, 1], expected, rtol=1e-12)


@pytest.mark.parametrize("labels", [[1.0, 2.0, 3.0], [10.5, 20.5, 30.5]])
@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("kwargs", [{"p": 0}, {"p": 1}, {"p": 2}, {"n_perm": 50}])
def test_mackwolfe_peak_is_a_position_for_float_labels(labels, sort, kwargs):
    columns = {"val_col": "value", "group_col": "group", "sort": sort}
    data = long_frame(PAIRED, labels=labels)
    reference = long_frame(PAIRED, labels=["a", "b", "c"])

    assert_same_result(sp.test_mackwolfe, kwargs, data, reference, **columns)


@pytest.mark.parametrize("labels", [[1, 2, 3], [1.0, 2.0, 3.0], ["a", "b", "c"]])
@pytest.mark.parametrize(
    "function,kwargs",
    [case(sp.test_mackwolfe, n_perm=200), case(sp.posthoc_npm_test, nperm=200)],
)
def test_seeded_permutations_do_not_depend_on_the_sorting_algorithm(function, kwargs, labels):
    # Short arrays are sorted stably by every algorithm, so use many interleaved rows.
    values = np.random.default_rng(3).normal(size=150)
    data = pd.DataFrame({"value": values, "group": np.tile(labels, 50)})
    reference = data.sort_values("group", kind="stable")

    assert_same_result(
        function, {**kwargs, "sort": True}, data, reference, val_col="value", group_col="group"
    )


def test_missing_objects_stay_missing():
    data = long_frame(SAMPLES, dtype=object, convert=int)
    data.loc[[1, 7], "value"] = [None, pd.NA]
    reference = long_frame(SAMPLES)
    reference.loc[[1, 7], "value"] = np.nan

    assert_same_result(sp.posthoc_scheffe, {}, data, reference, val_col="value", group_col="group")


def test_numeric_text_is_not_silently_converted():
    data = long_frame(SAMPLES, dtype=object, convert=str)

    converted, value_col, _ = posthocs.__convert_to_df(data, "value", "group")

    assert converted[value_col].tolist() == data["value"].tolist()


@pytest.mark.parametrize("convert", [bool, Decimal])
@pytest.mark.parametrize("ret", ["filtered", "outliers", "indices", "outliers_indices"])
def test_iqr_supports_booleans_and_decimals(convert, ret):
    values = [1, 1, 1, 0, 1, 1, 1, 1]
    data = np.array([convert(value) for value in values])

    actual = sp.outliers_iqr(data, ret=ret)

    expected = sp.outliers_iqr(np.array(values, dtype=float), ret=ret)
    np.testing.assert_array_equal(actual.astype(float), expected)
    if ret in ("filtered", "outliers"):
        assert actual.dtype == data.dtype


@pytest.mark.parametrize("dtype", ["float32", "Float32", "Float64"])
def test_sign_table_keeps_thresholds_for_every_p_value_type(dtype):
    p_values = pd.DataFrame([[1.0, 0.01, 0.2], [0.01, 1.0, 0.0004], [0.2, 0.0004, 1.0]])
    data = p_values.astype(dtype)
    original = data.copy(deep=True)

    actual = sp.sign_table(data)

    assert actual.to_numpy().tolist() == [["-", "*", "NS"], ["*", "-", "***"], ["NS", "***", "-"]]
    pd.testing.assert_frame_equal(data, original)
