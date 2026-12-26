"""Closed distribution selectors must fail before processing observations."""

import numpy as np
import pandas as pd
import pytest

import scikit_posthocs as sp
from scikit_posthocs import _posthocs
from tests._input_cases import block_input

SAMPLES = np.array([[1.0, 4.0, 7.0], [2.0, 5.0, 8.0], [3.0, 6.0, 9.0]])
BLOCKS = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 5.0], [6.0, 3.0, 4.0], [2.0, 7.0, 5.0]])
CASES = [
    pytest.param(sp.posthoc_nemenyi, SAMPLES, ("chi", "tukey"), id="nemenyi"),
    pytest.param(sp.posthoc_quade, BLOCKS, ("t", "normal"), id="quade"),
]


def assert_invalid(function, data, dist, options, **kwargs):
    with pytest.raises(ValueError) as error:
        function(data, dist=dist, **kwargs)
    message = str(error.value)
    assert "dist" in message
    assert all(option in message for option in options)


@pytest.mark.parametrize("dist", ["normal", "t", "unknown", "CHI", "chi ", " chi", ""])
def test_nemenyi_rejects_unknown_distribution(dist):
    assert_invalid(sp.posthoc_nemenyi, SAMPLES, dist, ("chi", "tukey"))


@pytest.mark.parametrize("dist", ["chi", "tukey", "norml", "T", "normal ", " normal", ""])
def test_quade_rejects_unknown_distribution(dist):
    assert_invalid(sp.posthoc_quade, BLOCKS, dist, ("t", "normal"))


def test_quade_rejects_typo_in_melted_input():
    data, kwargs = block_input(BLOCKS, "melted")
    assert_invalid(sp.posthoc_quade, data, "norml", ("t", "normal"), **kwargs)


@pytest.mark.parametrize("function,data,options", CASES)
@pytest.mark.parametrize(
    "kind",
    [
        "none",
        "boolean",
        "integer",
        "float",
        "bytes",
        "list",
        "mapping",
        "array-0d",
        "array-1d",
        "array-many",
        "array-2d",
        "missing",
    ],
)
def test_distribution_must_be_a_scalar_string(function, data, options, kind):
    first = options[0]
    dist = {
        "none": None,
        "boolean": True,
        "integer": 1,
        "float": 1.0,
        "bytes": first.encode(),
        "list": [first],
        "mapping": {"dist": first},
        "array-0d": np.array(first),
        "array-1d": np.array([first]),
        "array-many": np.array(options),
        "array-2d": np.array([[first]]),
        "missing": pd.NA,
    }[kind]
    assert_invalid(function, data, dist, options)


@pytest.mark.parametrize("function,data,options", CASES)
def test_distribution_is_validated_before_data(function, data, options, monkeypatch):
    def unexpected_processing(*args, **kwargs):
        pytest.fail("data processing started before dist validation")

    for name in ("__convert_to_df", "__complete_block_matrix", "__convert_to_block_df"):
        monkeypatch.setattr(_posthocs, name, unexpected_processing)
    assert_invalid(function, object(), "unsupported", options)


@pytest.mark.parametrize(
    "function,data,dist,expected",
    [
        (
            sp.posthoc_nemenyi,
            SAMPLES,
            "chi",
            [0.9048374180359596, 0.6703200460356393, 0.9048374180359596],
        ),
        (
            sp.posthoc_nemenyi,
            SAMPLES,
            "tukey",
            [0.8956377103362311, 0.6438272363931093, 0.8956377103362311],
        ),
        (
            sp.posthoc_quade,
            BLOCKS,
            "t",
            [0.8206886630202980, 0.4389345975395261, 0.5754616504274333],
        ),
        (
            sp.posthoc_quade,
            BLOCKS,
            "normal",
            [0.7962534147376392, 0.3661565601940605, 0.5186050164287256],
        ),
    ],
    ids=["nemenyi-chi", "nemenyi-tukey", "quade-t", "quade-normal"],
)
def test_valid_distributions_match_references(function, data, dist, expected):
    # Rational rank calculations and 80-digit tail evaluations; these are
    # references for the existing approximations, not exact permutation tails.
    ordinary = function(data, dist=dist)
    np.testing.assert_allclose(
        ordinary.to_numpy()[np.triu_indices(3, 1)], expected, rtol=1e-13, atol=0
    )
    pd.testing.assert_frame_equal(ordinary, function(data, dist=np.str_(dist)), check_exact=True)


@pytest.mark.parametrize("function,data,options", CASES)
def test_default_distribution_is_preserved(function, data, options):
    pd.testing.assert_frame_equal(function(data), function(data, dist=options[0]), check_exact=True)
