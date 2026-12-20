import numpy as np
import pytest

import scikit_posthocs as sp
from scikit_posthocs._adjustment import adjust_pvalues
from tests._adjustment_reference import DEFINITIONS, reference_adjustment

ALIASES = {
    "bonferroni": ["b", "bonf"],
    "sidak": ["s"],
    "holm": ["h"],
    "holm-sidak": ["hs"],
    "simes-hochberg": ["sh"],
    "hommel": ["ho"],
    "fdr_bh": ["fdr_i", "fdr_p", "fdri", "fdrp"],
    "fdr_by": ["fdr_n", "fdr_c", "fdrn", "fdrcorr"],
    "fdr_tsbh": ["fdr_2sbh"],
    "fdr_tsbky": ["fdr_2sbky", "fdr_twostage"],
}


def assert_matches_definition(p_values, method):
    np.testing.assert_allclose(
        adjust_pvalues(p_values, method),
        reference_adjustment(p_values, method),
        rtol=1e-13,
        atol=0,
    )


@pytest.mark.parametrize("method", DEFINITIONS)
@pytest.mark.parametrize(
    "p_values",
    [
        [0.03],
        [1.0],
        [0.04, 0.01],
        [0.0, 1.0, 0.5],
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        [0.02, 0.02, 0.5, 0.02, 0.5, 0.9],
        [1e-300, 1e-20, 1e-9, 0.2, 0.7, 0.04],
        [0.001, 0.002, 0.003, 0.004, 0.005, 0.006],
        [0.6, 0.7, 0.8, 0.9, 0.95, 0.99],
        [0.05 / 1.05, 0.05, 0.025, 0.05 / 3, 0.0125, 0.01],
    ],
)
def test_adjustment_matches_definition_at_boundaries(method, p_values):
    assert_matches_definition(np.array(p_values), method)


@pytest.mark.parametrize("method", DEFINITIONS)
def test_adjustment_matches_definition_for_random_families(method):
    rng = np.random.default_rng(731)
    for size in (1, 2, 3, 6, 10, 45):
        for _ in range(20):
            p_values = rng.uniform(size=size) ** rng.integers(1, 6)
            assert_matches_definition(p_values, method)
            assert_matches_definition(p_values.round(1), method)


@pytest.mark.parametrize(
    ("method", "alias"), [(method, alias) for method in ALIASES for alias in ALIASES[method]]
)
def test_adjustment_aliases_select_the_same_method(method, alias):
    p_values = np.array([0.001, 0.012, 0.02, 0.2, 0.6])
    np.testing.assert_array_equal(adjust_pvalues(p_values, alias), adjust_pvalues(p_values, method))


@pytest.mark.parametrize("method", DEFINITIONS)
@pytest.mark.parametrize("undefined", [[0], [4], [1, 3], [0, 1, 2, 3, 4]])
def test_adjustment_ignores_undefined_p_values(method, undefined):
    p_values = np.array([0.01, 0.2, 0.3, 0.02, 0.004])
    p_values[undefined] = np.nan
    defined = ~np.isnan(p_values)

    with np.errstate(all="raise"):
        actual = adjust_pvalues(p_values, method)

    expected = np.full(5, np.nan)
    if defined.any():
        expected[defined] = reference_adjustment(p_values[defined], method)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("method", DEFINITIONS)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_one_undefined_comparison_keeps_the_others(method):
    samples = [[3.0] * 5, [3.0] * 5, [1.0, 2.0, 4.0, 5.0, 6.0], [4.0, 6.0, 7.0, 8.0, 9.0]]

    raw = sp.posthoc_ttest(samples).to_numpy()
    adjusted = sp.posthoc_ttest(samples, p_adjust=method).to_numpy()

    upper = np.triu_indices(4, 1)
    assert np.isnan(raw[upper]).tolist() == [True] + [False] * 5
    assert np.isnan(adjusted[0, 1])
    np.testing.assert_allclose(
        adjusted[upper][1:], reference_adjustment(raw[upper][1:], method), rtol=1e-12
    )


@pytest.mark.parametrize("method", DEFINITIONS)
def test_adjustment_handles_no_comparisons_and_unit_p_values_without_warnings(method):
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(adjust_pvalues(np.array([]), method), [])
        np.testing.assert_array_equal(adjust_pvalues(np.ones(3), method), np.ones(3))


def test_adjustment_ignores_case_and_does_not_mutate_input():
    p_values = np.array([0.3, 0.01, 0.02])
    original = p_values.copy()

    actual = adjust_pvalues(p_values, "Holm")

    np.testing.assert_allclose(actual, [0.3, 0.03, 0.04])
    np.testing.assert_array_equal(p_values, original)


def test_unknown_adjustment_is_rejected():
    with pytest.raises(ValueError, match="'holms' is not recognized"):
        sp.posthoc_dunn([[1, 2, 3], [4, 5, 6]], p_adjust="holms")
