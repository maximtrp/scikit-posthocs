"""Hierarchical estimator labels must not change complete-block comparisons."""

import numpy as np
import pandas as pd
import pytest

import scikit_posthocs as sp

FUNCTIONS = [
    sp.posthoc_nemenyi_friedman,
    sp.posthoc_conover_friedman,
    sp.posthoc_siegel_friedman,
    sp.posthoc_miller_friedman,
    sp.posthoc_durbin,
    sp.posthoc_quade,
]
SCORES = np.array(
    [
        [0.10, 0.13, 0.11, 0.20],
        [0.12, 0.11, 0.10, 0.24],
        [0.21, 0.19, 0.20, 0.30],
        [0.14, 0.12, 0.10, 0.21],
        [0.12, 0.15, 0.13, 0.26],
        [0.18, 0.14, 0.12, 0.28],
    ]
)
LABELS = [("linear", "default"), ("linear", "tuned"), ("tree", "default"), ("tree", "tuned")]


@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize("missing_level", [None, 0, 1])
def test_complete_block_multiindex_labels(function, missing_level):
    labels = [list(label) for label in LABELS]
    if missing_level is not None:
        labels[0][missing_level] = None
    columns = pd.MultiIndex.from_tuples(labels, names=["family", "configuration"])
    data = pd.DataFrame(SCORES, columns=columns)
    original = data.copy(deep=True)
    # The same tuple-valued labels in an ordinary Index already work.
    flat = data.copy()
    flat.columns = pd.Index(columns.to_numpy(), tupleize_cols=False)

    actual = function(data)

    pd.testing.assert_frame_equal(actual, function(flat))
    np.testing.assert_allclose(actual, function(SCORES))
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("function", [f for f in FUNCTIONS if f is not sp.posthoc_conover_friedman])
def test_sorted_multiindex_labels_follow_the_same_model_scores(function):
    columns = pd.MultiIndex.from_tuples(LABELS)
    permutation = [3, 1, 0, 2]
    data = pd.DataFrame(SCORES, columns=columns).iloc[:, permutation]

    actual = function(data, sort=True)

    expected = function(SCORES)
    np.testing.assert_allclose(actual, expected)
    assert actual.index.tolist() == LABELS


@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize("sort", [False, True])
def test_duplicate_multiindex_labels_keep_block_validation(function, sort):
    columns = pd.MultiIndex.from_tuples([LABELS[0], LABELS[0], *LABELS[2:]])
    data = pd.DataFrame(SCORES, columns=columns)
    flat = data.copy()
    flat.columns = pd.Index(columns.to_numpy(), tupleize_cols=False)
    with pytest.raises(ValueError) as expected:
        function(flat, sort=sort)
    with pytest.raises(ValueError) as actual:
        function(data, sort=sort)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("function", FUNCTIONS)
def test_missing_scalar_label_is_not_a_missing_tuple_component(function):
    data = pd.DataFrame(SCORES, columns=["linear", None, "tree", "other"])
    actual = function(data)
    expected = function(SCORES[:, [0, 2, 3]])
    np.testing.assert_allclose(actual, expected)
    assert actual.index.tolist() == ["linear", "tree", "other"]


@pytest.mark.parametrize("function", FUNCTIONS)
def test_tuple_and_scalar_model_names_remain_distinct(function):
    labels = [("linear", "tuned"), "linear", "tuned", ("tree", "default")]
    data = pd.DataFrame(SCORES, columns=pd.Index(labels, tupleize_cols=False))
    actual = function(data)
    np.testing.assert_allclose(actual, function(SCORES))
    assert actual.index.tolist() == labels
