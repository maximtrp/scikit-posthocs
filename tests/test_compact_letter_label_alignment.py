"""Labels must be aligned before positional pair relationships are used."""

import warnings

import numpy as np
import pandas as pd
import pytest

import scikit_posthocs as sp


def represented(result):
    letters = [set(s.replace(" ", "")) for s in result]
    return np.array([[bool(x & y) for y in letters] for x in letters])


def expected_graph(values, alpha=0.05):
    same = (values >= alpha) | (values < 0)
    np.fill_diagonal(same, True)
    return same


@pytest.mark.parametrize("maxiter", [0, 1, 100])
def test_reordered_posthoc_output(maxiter):
    # Different column ordering can arise while rearranging a genuine
    # posthoc matrix for display. The groups and relationships are unchanged.
    values = sp.posthoc_dunn(
        [[1.0, 2.0, 3.0, 4.0], [1.1, 2.1, 3.1, 4.1], [20.0, 21.0, 22.0, 23.0]],
        p_adjust="holm",
    )
    reordered = values.iloc[:, [2, 0, 1]]
    original = reordered.copy(deep=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        normal_result = sp.compact_letter_display(values, maxiter=maxiter)
        actual = sp.compact_letter_display(reordered, maxiter=maxiter)
    pd.testing.assert_series_equal(actual, normal_result)
    np.testing.assert_array_equal(represented(actual), expected_graph(values.to_numpy()))
    pd.testing.assert_frame_equal(reordered, original)


@pytest.mark.parametrize(
    "labels",
    [
        ["x", "y", "z", "w"],
        [10, 50, 20, 30],
        ["group-A", 9, "group-B", 3.25],
        pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1), ("b", 2)]),
        pd.CategoricalIndex(["d", "a", "z", "q"], categories=["q", "d", "a", "z"]),
    ],
)
def test_columns_follow_row_order_and_custom_names(labels):
    vals = np.array(
        [
            [-1, 0.9, 0.01, 0.02],
            [0.9, -1, 0.01, 0.8],
            [0.01, 0.01, -1, 0.6],
            [0.02, 0.8, 0.6, -1],
        ]
    )
    values = pd.DataFrame(vals, index=labels, columns=labels)
    reordered = values.iloc[:, [3, 1, 0, 2]]
    names = ["a", "b", "c", "d"]
    actual = sp.compact_letter_display(reordered, names=names)
    expected = sp.compact_letter_display(values, names=names)
    pd.testing.assert_series_equal(actual, expected)
    assert actual.index.tolist() == names
    np.testing.assert_array_equal(represented(actual), expected_graph(vals))


@pytest.mark.parametrize(
    "rows, cols",
    [
        (["A", "B", "C"], ["B", "C", "D"]),
        (["A", "A", "B"], ["A", "B", "A"]),
        (["A", "B", "C"], ["A", "B", "B"]),
        (["A", "B"], ["A", "B", "C"]),
    ],
)
def test_incompatible_differently_labeled_axes(rows, cols):
    values = pd.DataFrame(np.ones((len(rows), len(cols))), index=rows, columns=cols)
    with pytest.raises(ValueError, match="row and column labels"):
        sp.compact_letter_display(values)


@pytest.mark.parametrize("n", [0, 1, 2, 6])
def test_already_aligned_dataframe_matches_array(n):
    rng = np.random.default_rng(n)
    upper = np.triu(rng.uniform(0, 1, (n, n)), 1)
    vals = upper + upper.T
    np.fill_diagonal(vals, -1)
    labels = [f"grp-{i}" for i in range(n)]
    frame = pd.DataFrame(vals, index=labels, columns=labels)
    pd.testing.assert_series_equal(
        sp.compact_letter_display(frame),
        sp.compact_letter_display(vals, names=labels),
    )


@pytest.mark.parametrize("seed", [0, 3, 7, 11, 17, 21, 39, 71])
@pytest.mark.parametrize("maxiter", [0, 1, 100])
def test_random_permutations_obey_independent_pairwise_oracle(seed, maxiter):
    rng = np.random.default_rng(seed)
    for n in [2, 3, 4, 6, 8, 10]:
        for _ in range(10):
            vals = np.triu(rng.choice([0.0, 0.0499, 0.05, 0.1, 1.0], (n, n)), 1)
            vals += vals.T
            np.fill_diagonal(vals, -1)
            labels = [f"model-{i}" for i in rng.permutation(n)]
            values = pd.DataFrame(vals, index=labels, columns=labels)
            shuffled = values.iloc[:, rng.permutation(n)]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                actual = sp.compact_letter_display(shuffled, maxiter=maxiter)
            np.testing.assert_array_equal(represented(actual), expected_graph(vals))
            assert actual.index.tolist() == labels


@pytest.mark.parametrize(
    "rows,cols",
    [
        (pd.Index([0.5, 1.5]), pd.IntervalIndex.from_tuples([(0, 2), (2, 3)])),
        (pd.Index([0.5, 2.5]), pd.IntervalIndex.from_tuples([(0, 2), (2, 3)])),
        (pd.Index([0.5, 1.5]), pd.IntervalIndex.from_tuples([(0, 2), (1, 3)])),
        (
            pd.Index(["2020-01", "2020-02"]),
            pd.DatetimeIndex(["2020-01-01", "2020-02-01"]),
        ),
        (
            pd.Index(["2020-01", "2020-02"]),
            pd.PeriodIndex(["2020-01", "2020-02"], freq="M"),
        ),
    ],
)
def test_nonexact_subclass_lookup_cannot_align_axes(rows, cols):
    frame = pd.DataFrame([[1, 0.01], [0.01, 1]], index=rows, columns=cols)
    with pytest.raises(ValueError, match="uniquely identify the same groups"):
        sp.compact_letter_display(frame)


@pytest.mark.parametrize(
    "rows,cols",
    [
        (
            pd.CategoricalIndex(["a", "b", "c"], categories=["a", "b", "c", "x"], ordered=True),
            pd.CategoricalIndex(["a", "b", "c"], categories=["b", "c", "a", "z"], ordered=True),
        ),
        (
            pd.MultiIndex.from_tuples([("a", 1), ("a", None), ("b", 2)]),
            pd.MultiIndex.from_tuples([("a", 1), ("a", float("nan")), ("b", 2)]),
        ),
        (
            pd.IntervalIndex.from_tuples([(0, 2), (1, 3), (2, 4)]),
            pd.IntervalIndex.from_tuples([(0, 2), (1, 3), (2, 4)]),
        ),
        (
            pd.DatetimeIndex(["2020-01-01", "2020-02-01", "2020-03-01"], tz="UTC"),
            pd.DatetimeIndex(["2020-01-01", "2020-02-01", "2020-03-01"], tz="UTC").tz_convert(
                "America/New_York"
            ),
        ),
    ],
)
def test_exact_label_value_alignment_across_index_metadata(rows, cols):
    values = np.array([[-1, 0.01, 0.5], [0.01, -1, 0.5], [0.5, 0.5, -1]])
    frame = pd.DataFrame(values, index=rows, columns=cols).iloc[:, [2, 0, 1]]
    original = frame.copy(deep=True)
    actual = sp.compact_letter_display(frame, names=["a", "b", "c"])
    assert actual.index.tolist() == ["a", "b", "c"]
    np.testing.assert_array_equal(represented(actual), expected_graph(values))
    pd.testing.assert_frame_equal(frame, original)
