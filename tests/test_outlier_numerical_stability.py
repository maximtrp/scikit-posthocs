"""Scale regressions with exact binary inputs and known statistical outcomes."""

import numpy as np
import pandas as pd
import pytest

import scikit_posthocs as sp

NO_OUTLIER = np.arange(-2.0, 3.0)
ONE_OUTLIER = np.array([0.0] * 20 + [100.0])
ROSNER = np.array(
    [
        -0.25,
        0.68,
        0.94,
        1.15,
        1.20,
        1.26,
        1.26,
        1.34,
        1.38,
        1.43,
        1.49,
        1.49,
        1.55,
        1.56,
        1.58,
        1.65,
        1.69,
        1.70,
        1.76,
        1.77,
        1.81,
        1.91,
        1.94,
        1.96,
        1.99,
        2.06,
        2.09,
        2.10,
        2.14,
        2.15,
        2.23,
        2.24,
        2.26,
        2.35,
        2.37,
        2.40,
        2.47,
        2.54,
        2.62,
        2.64,
        2.90,
        2.92,
        2.92,
        2.93,
        3.21,
        3.26,
        3.30,
        3.59,
        3.68,
        4.30,
        4.64,
        5.34,
        5.42,
        6.01,
    ]
)


@pytest.mark.parametrize(
    "values, position",
    [
        pytest.param(np.ldexp(NO_OUTLIER, -700), None, id="underflow"),
        # Exact R^2 = 200/57 < c_6^2; underflow gives a finite but incorrect R.
        pytest.param(
            np.ldexp(np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 8.0]), -537), None, id="partial-underflow"
        ),
        pytest.param(np.ldexp(ONE_OUTLIER, 700), 20, id="squared-overflow"),
        pytest.param(np.ldexp(ONE_OUTLIER, 970) + np.ldexp(1.0, 1020), 20, id="mean-overflow"),
        pytest.param(np.ldexp(np.array([-1.0] + [1.0] * 20), 1023), 0, id="subtraction-overflow"),
        pytest.param(
            np.append(np.ldexp(np.ones(20), 1023), np.finfo(float).max), 20, id="midpoint-overflow"
        ),
        pytest.param(
            np.append(np.full(20, 0.1), np.nextafter(0.1, 1.0)), 20, id="adjacent-float-offset"
        ),
        pytest.param(np.ldexp(NO_OUTLIER.astype(np.float32), -80), None, id="float32-underflow"),
        pytest.param(np.ldexp(ONE_OUTLIER.astype(np.float32), 80), 20, id="float32-overflow"),
    ],
)
def test_extreme_scale_decisions_and_original_returns(values, position):
    original = values.copy()
    expected = np.zeros(values.size, dtype=bool)
    if position is not None:
        expected[position] = True
    reject = sp.outliers_grubbs(values, hypo=True)
    assert isinstance(reject, (bool, np.bool_))
    assert bool(reject) == (position is not None)
    grubbs = sp.outliers_grubbs(values)
    np.testing.assert_array_equal(grubbs, values[~expected])
    assert grubbs.dtype == values.dtype
    mask = sp.outliers_gesd(values, outliers=2, hypo=True)
    assert mask.dtype == np.dtype(bool)
    np.testing.assert_array_equal(mask, expected)
    gesd = sp.outliers_gesd(values, outliers=2)
    np.testing.assert_array_equal(gesd, np.sort(values[~expected]))
    assert gesd.dtype == values.dtype
    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize("order", ["forward", "reverse", "shuffle"])
def test_gesd_rebuilds_each_active_sample_from_original_values(order):
    values = np.array([0.0] * 20 + [np.ldexp(100.0, -700), np.ldexp(1.0, 700)])
    if order == "reverse":
        values = values[::-1]
    elif order == "shuffle":
        values = values[np.random.default_rng(73).permutation(values.size)]
    expected = values != 0
    np.testing.assert_array_equal(sp.outliers_gesd(values, 3, hypo=True), expected)
    np.testing.assert_array_equal(sp.outliers_gesd(values, 3), np.zeros(20))


@pytest.mark.parametrize("position", [0, 10, 20])
@pytest.mark.parametrize("representation", ["list", "array", "series", "strided"])
def test_scaled_input_positions_representations_and_no_mutation(position, representation):
    values = np.ldexp(np.insert(np.zeros(20), position, 100.0), 700)
    if representation == "list":
        values = values.tolist()
    elif representation == "series":
        values = pd.Series(values, index=np.arange(21)[::-1] + 100)
    elif representation == "strided":
        storage = np.zeros(42)
        storage[::2] = values
        values = storage[::2]
        assert not values.flags.c_contiguous
    before = np.asarray(values).copy()
    expected = np.zeros(21, dtype=bool)
    expected[position] = True
    np.testing.assert_array_equal(sp.outliers_gesd(values, 3, hypo=True), expected)
    np.testing.assert_array_equal(sp.outliers_grubbs(values), before[~expected])
    np.testing.assert_array_equal(sp.outliers_gesd(values, 3), np.sort(before[~expected]))
    np.testing.assert_array_equal(values, before)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("exponent", [-700, 0, 700])
def test_exact_affine_transforms_preserve_the_method_and_output_order(sign, exponent):
    base = np.array([1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 0.0, 2.0, 1.0, 0.0, 100.0])
    shifted = sign * base + 8
    values = np.ldexp(shifted, exponent)
    np.testing.assert_array_equal(np.ldexp(values, -exponent), shifted)
    np.testing.assert_array_equal(shifted - 8, sign * base)
    expected = np.arange(base.size) == 10
    assert sp.outliers_grubbs(values, hypo=True)
    np.testing.assert_array_equal(sp.outliers_grubbs(values), values[:-1])
    np.testing.assert_array_equal(sp.outliers_gesd(values, 3, hypo=True), expected)
    np.testing.assert_array_equal(sp.outliers_gesd(values, 3), np.sort(values[:-1]))


@pytest.mark.parametrize("tail", [[100.0, 100.0], [100.0, -100.0], [-100.0, 100.0]])
@pytest.mark.parametrize("exponent", [-700, 0, 700])
def test_tied_maxima_remove_one_observation_at_the_first_active_position(tail, exponent):
    values = np.ldexp(np.array(tail + [0.0] * 20), exponent)
    expected = np.zeros(22, dtype=bool)
    expected[0] = True
    np.testing.assert_array_equal(sp.outliers_gesd(values, 1, hypo=True), expected)
    assert sp.outliers_grubbs(values, hypo=True)
    np.testing.assert_array_equal(sp.outliers_grubbs(values), values[1:])
    np.testing.assert_array_equal(sp.outliers_gesd(values, 1), np.sort(values[1:]))


@pytest.mark.parametrize("dtype", [np.int16, np.int64, np.uint64, np.float32, np.float64])
def test_ordinary_dtypes_preserve_original_observations(dtype):
    values = ONE_OUTLIER.astype(dtype)
    assert sp.outliers_grubbs(values, hypo=True)
    for actual in [sp.outliers_grubbs(values), sp.outliers_gesd(values, 3)]:
        np.testing.assert_array_equal(actual, values[:-1])
        assert actual.dtype == values.dtype


@pytest.mark.parametrize("exponent", [-700, 0, 700])
def test_rosner_all_stages_original_positions_and_report(exponent, capsys):
    # NIST's Rosner sample has 54 values. Stage 1 does not reject, stage 3 does.
    values = np.ldexp(ROSNER[::-1], exponent)
    expected = np.arange(values.size) < 3
    mask = sp.outliers_gesd(values, 10, hypo=True, report=True)
    np.testing.assert_array_equal(mask, expected)
    report = capsys.readouterr().out.splitlines()
    assert report[:11] == [
        "H0: no outliers in the data",
        "Ha: up to 10 outliers in the data",
        "Significance level:  α = 0.05",
        "Reject H0 if Ri > Critical Value (λi)",
        "",
        "Summary Table for Two-Tailed Test",
        "---------------------------------------",
        "      Exact           Test     Critical",
        "  Number of      Statistic    Value, λi",
        "Outliers, i      Value, Ri          5 %",
        "---------------------------------------",
    ]
    assert len(report) == 21
    rows = [line.split() for line in report[11:]]
    assert [int(row[0]) for row in rows] == list(range(1, 11))
    # Published values, rounded to the existing three-decimal report format.
    np.testing.assert_array_equal(
        [float(row[1]) for row in rows[:5]], [3.119, 2.943, 3.179, 2.810, 2.816]
    )
    np.testing.assert_array_equal(
        [float(row[2]) for row in rows[:5]], [3.159, 3.151, 3.144, 3.136, 3.128]
    )
    assert [row[0] for row in rows if row[-1] == "*"] == ["3"]
    np.testing.assert_array_equal(sp.outliers_gesd(values, 10), np.sort(values[~expected]))
    assert capsys.readouterr().out == ""


def test_constants_exhausted_dispersion_and_global_random_state(capsys):
    state = np.random.get_state()
    with np.errstate(invalid="ignore", divide="ignore"):
        for values in [np.zeros(21), np.ones(21), np.ldexp(np.ones(21), 1020)]:
            assert not sp.outliers_grubbs(values, hypo=True)
            np.testing.assert_array_equal(sp.outliers_grubbs(values), values)
            assert not sp.outliers_gesd(values, 3, hypo=True, report=True).any()
            np.testing.assert_array_equal(sp.outliers_gesd(values, 3), values)
        expected = np.arange(21) == 20
        np.testing.assert_array_equal(sp.outliers_gesd(ONE_OUTLIER, 3, hypo=True), expected)
    after = np.random.get_state()
    assert state[0] == after[0]
    np.testing.assert_array_equal(state[1], after[1])
    assert state[2:] == after[2:]
    assert "nan" in capsys.readouterr().out


@pytest.mark.parametrize("exponent", [-700, 0, 700])
def test_symmetric_sample_retains_first_extreme_despite_centering_roundoff(exponent):
    # These stored binary values cancel exactly in pairs. Centering at the first
    # extreme can round the mean away from the midpoint and select the second.
    small = np.arange(1, 7) * 0.03
    values = np.ldexp(np.concatenate(([100.0, -100.0], small, -small)), exponent)
    expected = np.arange(values.size) == 0
    assert sp.outliers_grubbs(values, hypo=True)
    np.testing.assert_array_equal(sp.outliers_grubbs(values), values[1:])
    np.testing.assert_array_equal(sp.outliers_gesd(values, 1, hypo=True), expected)


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([0] * 20 + [2**700], id="huge-python-int"),
        pytest.param(np.ldexp(ONE_OUTLIER, 700).astype(object), id="object-overflow"),
        pytest.param(np.ldexp(ONE_OUTLIER, -700).astype(object), id="object-underflow"),
    ],
)
def test_object_arrays_of_real_numbers_are_rescaled(values):
    expected = np.arange(21) == 20
    assert sp.outliers_grubbs(values, hypo=True)
    np.testing.assert_array_equal(sp.outliers_gesd(values, 2, hypo=True), expected)
    for filtered in [sp.outliers_grubbs(values), sp.outliers_gesd(values, 2)]:
        assert filtered.dtype == object
        assert filtered.tolist() == list(values[:-1])


@pytest.mark.parametrize("function", [sp.outliers_grubbs, sp.outliers_gesd])
@pytest.mark.parametrize("invalid", [None, "1"])
def test_object_arrays_with_non_numeric_values_are_rejected(function, invalid):
    with pytest.raises(TypeError):
        function(np.array([0.0] * 20 + [invalid], dtype=object))


@pytest.mark.parametrize("exponent", [-1060, -700, 0, 700, 1015])
def test_tietjen_is_scale_invariant(exponent):
    np.random.seed(0)
    values = np.ldexp(np.array([100.0] + [-1.0, 0.0, 1.0, 2.0] * 5 + [-100.0]), exponent)
    original = values.copy()
    assert sp.outliers_tietjen(values, 2, hypo=True)
    np.testing.assert_array_equal(sp.outliers_tietjen(values, 2), values[1:-1])
    assert not sp.outliers_tietjen(np.ldexp(NO_OUTLIER, exponent), 1, hypo=True)
    np.testing.assert_array_equal(values, original)
