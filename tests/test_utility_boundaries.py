"""Exact thresholds, rare branches and drawn output of the outlier, letter and plotting tools."""

import itertools
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba
from scipy import stats

import scikit_posthocs as sp
import scikit_posthocs._plotting as plotting

BLOCK_COLORS = ["1", "#fbd7d4", "#005a32", "#238b45", "#a1d99b"]


@pytest.fixture
def axes():
    figure, ax = plt.subplots()
    yield ax
    plt.close(figure)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n", [3, 4, 6, 11])
def test_grubbs_critical_value_separates_neighboring_statistics(seed, n):
    values = np.random.default_rng(seed).normal(size=n)
    statistic = np.max(abs(values - values.mean())) / values.std(ddof=1)
    # Invert the critical value to find the level at which this statistic is borderline.
    t_squared = n * (n - 2) * statistic**2 / ((n - 1) ** 2 - n * statistic**2)
    level = 2 * n * stats.t.sf(np.sqrt(t_squared), n - 2)

    if level < 0.99:
        assert sp.outliers_grubbs(values, hypo=True, alpha=level * 1.001)
    assert not sp.outliers_grubbs(values, hypo=True, alpha=min(level * 0.999, 1))


def gesd_levels(values, maximum):
    """Return the removed positions and the level at which each step becomes significant."""
    remaining = list(range(len(values)))
    positions, levels = [], []
    for _ in range(maximum):
        sample, n = values[remaining], len(remaining)
        deviations = abs(sample - sample.mean())
        statistic = deviations.max() / sample.std(ddof=1)
        t_squared = n * (n - 2) * statistic**2 / ((n - 1) ** 2 - n * statistic**2)
        levels.append(2 * n * stats.t.sf(np.sqrt(t_squared), n - 2))
        positions.append(remaining.pop(int(np.argmax(deviations))))
    return positions, levels


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n", [8, 13])
def test_gesd_critical_values_separate_neighboring_statistics(seed, n):
    values = np.random.default_rng(seed).normal(size=n)
    positions, levels = gesd_levels(values, 4)

    for level in levels:
        for alpha in (level * 0.999, level * 1.001):
            if alpha >= 1:
                continue
            rejected = max((i + 1 for i, other in enumerate(levels) if other < alpha), default=0)
            expected = np.zeros(n, dtype=bool)
            expected[positions[:rejected]] = True

            mask = sp.outliers_gesd(values, outliers=4, alpha=alpha, hypo=True)

            np.testing.assert_array_equal(mask, expected)


def test_gesd_report_lists_each_step_and_marks_rejections(capsys):
    values = np.array([0.1, -0.4, 0.3, 0.0, -0.2, 0.5, -0.1, 0.2, 9.0, -0.3])
    _, levels = gesd_levels(values, 2)
    assert levels[0] < 0.1 < levels[1]
    statistics, criticals = [], []
    for sample in (values, np.delete(values, 8)):
        n = len(sample)
        statistics.append(np.max(abs(sample - sample.mean())) / sample.std(ddof=1))
        t = stats.t.ppf(1 - 0.1 / (2 * n), n - 2)
        criticals.append((n - 1) * t / np.sqrt(n * (n - 2 + t**2)))

    sp.outliers_gesd(values, outliers=2, alpha=0.1, report=True)

    report = capsys.readouterr().out
    assert "up to 2 outliers" in report
    assert "α = 0.1" in report
    assert "10 %" in report
    rows = [line.split() for line in report.splitlines()[-2:]]
    expected = [
        [str(i), str(np.round(r, 3)), str(np.round(c, 3))]
        for i, (r, c) in enumerate(zip(statistics, criticals), 1)
    ]
    assert rows == [[*expected[0], "*"], expected[1]]


@pytest.mark.parametrize("shift", [0.0, 50.0])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_tietjen_statistic_and_removed_values_follow_the_mean(k, shift, monkeypatch):
    values = np.array([0.3, -0.2, 9.0, 0.1, -7.5, 0.4, -0.1, 6.0, 0.2, -0.5]) + shift
    farthest = np.argsort(abs(values - values.mean()))[::-1][:k]
    kept = np.delete(values, farthest)
    statistic = np.sum((kept - kept.mean()) ** 2) / np.sum((values - values.mean()) ** 2)
    np.testing.assert_equal(len(kept), len(values) - k)

    for critical, rejected in [(statistic * 1.001, True), (statistic * 0.999, False)]:
        monkeypatch.setattr(np, "percentile", lambda *_, value=critical: value)
        np.testing.assert_equal(sp.outliers_tietjen(values, k, hypo=True), rejected)
        np.testing.assert_array_equal(sp.outliers_tietjen(values, k), kept if rejected else values)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_tietjen_simulated_null_distribution_matches_direct_computation(k, monkeypatch):
    n, simulated = 7, {}

    def capture(statistics, level):
        simulated.update(values=np.array(statistics), level=level)
        return 0.0

    monkeypatch.setattr(np, "percentile", capture)
    np.random.seed(8128)
    sp.outliers_tietjen(np.arange(n) ** 2.0, k, alpha=0.025)
    np.random.seed(8128)
    draws = np.random.normal(size=(10000, n))

    distances = abs(draws - draws.mean(axis=1, keepdims=True))
    kept = np.take_along_axis(draws, np.argsort(distances, axis=1)[:, : n - k], axis=1)
    expected = kept.var(axis=1) * (n - k) / (draws.var(axis=1) * n)
    np.testing.assert_allclose(simulated["values"], expected, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(simulated["level"], 2.5)


def test_iqr_keeps_values_on_both_fences():
    # Quartiles are 2 and 6, so the fences are exactly -4 and 12.
    values = np.array([-4.0, 2.0, 2.0, 4.0, 6.0, 6.0, 12.0])
    np.testing.assert_array_equal(np.percentile(values, [25, 75]), [2, 6])

    np.testing.assert_array_equal(sp.outliers_iqr(values), values)
    np.testing.assert_array_equal(sp.outliers_iqr(values, ret="outliers", coef=1.49), [-4, 12])


def test_fisher_combination_returns_only_the_probability_by_default():
    assert np.ndim(sp.global_f_test([0.2, 0.4])) == 0


def test_compact_letters_treat_p_equal_to_alpha_as_nonsignificant():
    assert sp.compact_letter_display([[1, 0.05], [0.05, 1]]).tolist() == ["a", "a"]
    assert sp.compact_letter_display([[1, 0.05], [0.05, 1]], alpha=0.051).tolist() == ["a ", " b"]


@pytest.mark.parametrize(("p_value", "letters"), [(0.01, ["a ", "a ", " b"]), (0.5, ["a"] * 3)])
def test_compact_letters_join_groups_with_an_undefined_p_value(p_value, letters):
    p_values = [[1, np.nan, p_value], [np.nan, 1, p_value], [p_value, p_value, 1]]
    with pytest.warns(UserWarning, match=r"undefined p-values.*\(x, y\)"):
        actual = sp.compact_letter_display(p_values, names=["x", "y", "z"])
    assert actual.tolist() == letters


def test_compact_letters_shorten_a_long_list_of_undefined_pairs():
    with pytest.warns(UserWarning, match=r"\(10\).*\(0, 1\).*\(1, 2\), \.\.\.$"):
        sp.compact_letter_display(np.full((5, 5), np.nan))


def test_compact_letters_ignore_an_undefined_diagonal():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        letters = sp.compact_letter_display([[np.nan, 0.5], [0.5, np.nan]])
    assert letters.tolist() == ["a", "a"]


CONTROL_TESTS = [
    pytest.param(sp.posthoc_dunnett, {}, id="dunnett"),
    pytest.param(sp.posthoc_steel, {}, id="steel"),
    pytest.param(sp.posthoc_demsar, {}, id="demsar"),
    pytest.param(sp.posthoc_demsar, {"sort": True}, id="demsar-sorted"),
]


def control_comparison(function, options, groups):
    values = np.array([[1, 4, 9], [2, 6, 7], [3, 5, 8], [1, 7, 9]])[:, : len(groups)]
    data = pd.DataFrame(values, columns=groups)
    columns = {}
    if function is not sp.posthoc_demsar:
        data = data.melt(var_name="group", value_name="value")
        columns = {"val_col": "value", "group_col": "group"}
    return function(data, control=groups[0], **columns, **options)


@pytest.mark.parametrize(("function", "options"), CONTROL_TESTS)
@pytest.mark.parametrize("groups", [["a", "b", "c"], [0, 1, 2]], ids=["names", "numbers"])
def test_compact_letters_reject_comparisons_with_a_control(function, options, groups):
    p_values = control_comparison(function, options, groups)
    with pytest.raises(ValueError, match=f"control {groups[0]!r}.*sign_table"):
        sp.compact_letter_display(p_values)


@pytest.mark.parametrize(("function", "options"), CONTROL_TESTS)
def test_compact_letters_accept_a_control_and_a_single_treatment(function, options):
    p_values = control_comparison(function, options, ["a", "b"])
    expected = sp.compact_letter_display(p_values.to_numpy())
    assert sp.compact_letter_display(p_values).tolist() == expected.tolist()


@pytest.mark.parametrize(("function", "options"), CONTROL_TESTS)
@pytest.mark.parametrize("groups", [["a", "b", "c"], [0, 1, 2]], ids=["names", "numbers"])
def test_cd_diagram_rejects_comparisons_with_a_control(function, options, groups, axes):
    p_values = control_comparison(function, options, groups)
    ranks = dict(zip(groups, [1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match=f"control {groups[0]!r}.*sign_table"):
        sp.critical_difference_diagram(ranks, p_values, ax=axes)
    assert not axes.lines and not axes.texts


@pytest.mark.parametrize(("function", "options"), CONTROL_TESTS)
@pytest.mark.parametrize(("alpha", "crossbars"), [(0.0, 1), (1.1, 0)])
def test_cd_diagram_accepts_a_control_and_a_single_treatment(
    function, options, alpha, crossbars, axes
):
    p_values = control_comparison(function, options, ["a", "b"])
    artists = sp.critical_difference_diagram({"a": 1.0, "b": 2.0}, p_values, alpha=alpha, ax=axes)
    assert len(artists["crossbars"]) == crossbars


def test_cd_diagram_joins_groups_with_an_undefined_p_value(axes):
    p_values = pd.DataFrame([[1, np.nan, 0.01], [np.nan, 1, 0.01], [0.01, 0.01, 1]])
    artists = sp.critical_difference_diagram({0: 1.0, 1: 1.5, 2: 3.0}, p_values, ax=axes)
    assert [line.get_xdata().tolist() for (line,) in artists["crossbars"]] == [[1.0, 1.5]]


@pytest.mark.parametrize(("function", "options"), CONTROL_TESTS)
def test_sign_table_leaves_pairs_without_the_control_blank(function, options):
    table = sp.sign_table(control_comparison(function, options, ["a", "b", "c"]))
    assert table.loc["b", "c"] == table.loc["c", "b"] == ""
    assert "" not in table.loc["a"].tolist()


def test_sign_table_shows_undefined_p_values_without_a_control():
    table = sp.sign_table(pd.DataFrame([[1, np.nan], [np.nan, 1]]))
    assert [str(cell) for cell in table.to_numpy().ravel()] == ["-", "nan", "nan", "-"]


def test_compact_letters_use_the_whole_alphabet():
    letters = sp.compact_letter_display(np.eye(52))

    assert len({text.strip() for text in letters}) == 52


def test_compact_letters_order_groups_by_first_member_then_size():
    same = np.eye(5)
    for i, j in [(0, 1), (0, 2), (1, 2), (0, 3), (3, 4)]:
        same[i, j] = same[j, i] = 1

    letters = sp.compact_letter_display(same)

    assert letters.tolist() == ["ab ", "a  ", "a  ", " bc", "  c"]


def test_hartley_warns_only_for_unbalanced_groups(recwarn):
    sp.test_hartley([[1, 2, 4], [1, 5, 9]], n_perm=10)
    assert not [w for w in recwarn if "unbalanced" in str(w.message)]
    for samples in ([[1, 2, 4], [1, 5, 9, 11]], [[1, 2, 4], [1, 5, 9], [2, 3, 5, 8]]):
        with pytest.warns(UserWarning, match="unbalanced"):
            sp.test_hartley(samples, n_perm=10)


def test_hartley_uses_the_size_of_the_least_variable_group():
    with pytest.warns(UserWarning, match="unbalanced"):
        _, statistic, df = sp.test_hartley([[1, 5, 9, 13, 2], [1, 2, 4]], n_perm=10)

    np.testing.assert_allclose(statistic, np.var([1, 5, 9, 13, 2], ddof=1) / (7 / 3))
    assert df == 2


def test_osrt_accepts_a_single_residual_degree_of_freedom():
    pvalue, statistic, df = sp.test_osrt([[1.0, 2.0], [4.0]])

    scale = np.sqrt(0.5 / 2 * (1 / 2 + 1))
    np.testing.assert_allclose(statistic, 2.5 / scale)
    np.testing.assert_allclose(pvalue, stats.t.sf(statistic / np.sqrt(2), 1))
    assert df == 1


@pytest.mark.parametrize(
    ("value", "symbol", "code"),
    [
        (0.0, "***", 1),
        (np.nextafter(0.001, 0), "***", 1),
        (0.001, "**", 2),
        (np.nextafter(0.01, 0), "**", 2),
        (0.01, "*", 3),
        (np.nextafter(0.05, 0), "*", 3),
        (0.05, "NS", 0),
        (1.0, "NS", 0),
    ],
)
def test_significance_boundaries_agree_between_table_and_plot(value, symbol, code, axes):
    values = np.array([[1.0, value], [value, 1.0]])

    assert sp.sign_table(values).to_numpy().tolist() == [["-", symbol], [symbol, "-"]]
    sp.sign_plot(values, ax=axes)

    drawn = np.asarray(axes.collections[0].get_array()).reshape(2, 2)
    np.testing.assert_array_equal(drawn, [[-1, code], [code, -1]])


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_sign_plot_draws_each_category_in_its_own_color(flat, custom, axes):
    if flat:
        values = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 1]])
        palette = ["red", "lime", "blue"] if custom else ["1", "#fbd7d4", "#1a9641"]
        codes = np.array([[-1, 0, 1], [0, -1, 1], [1, 1, -1]])
    else:
        values = np.array([[1, 0.5, 0.0001, 0.005], [0.5, 1, 0.02, 0.5]] + [[0.5] * 4] * 2)
        palette = ["red", "lime", "blue", "cyan", "black"] if custom else BLOCK_COLORS
        codes = np.array([[-1, 0, 1, 2], [0, -1, 3, 0], [0, 0, -1, 0], [0, 0, 0, -1]])

    result = sp.sign_plot(values, flat=flat, ax=axes, cmap=palette if custom else None)

    mesh = axes.collections[0]
    axes.figure.canvas.draw()
    expected = [to_rgba(palette[code + 1]) for code in codes.ravel()]
    np.testing.assert_allclose(np.reshape(mesh.get_facecolors(), (-1, 4)), expected)
    if not flat:
        legend = result[1]
        np.testing.assert_allclose(legend.boundaries, [0, 1, 2, 3, 4])
        assert [text.get_text() for text in legend.ax.get_yticklabels()] == [
            "p < 0.001",
            "p < 0.01",
            "p < 0.05",
            "NS",
        ]
        np.testing.assert_allclose(
            legend.cmap(range(4)), [to_rgba(palette[i]) for i in (2, 3, 4, 1)]
        )


@pytest.mark.parametrize("flat", [False, True])
def test_sign_plot_labels_can_be_hidden_and_default_to_positions(flat):
    values = np.eye(3, dtype=int if flat else float)
    named = pd.DataFrame(values, index=list("abc"), columns=list("abc"))
    named = named.rename_axis(index="rows", columns="columns")
    figure, (shown, hidden, numbered) = plt.subplots(ncols=3)
    try:
        sp.sign_plot(named, flat=flat, ax=shown)
        sp.sign_plot(named, flat=flat, labels=False, ax=hidden)
        sp.sign_plot(values, g=[], flat=flat, ax=numbered)

        assert (shown.get_xlabel(), shown.get_ylabel()) == ("columns", "rows")
        assert (hidden.get_xlabel(), hidden.get_ylabel()) == ("", "")
        assert [text.get_text() for text in numbered.get_xticklabels()] == ["0", "1", "2"]
    finally:
        plt.close(figure)


@pytest.mark.parametrize("seed", range(12))
def test_maximal_cliques_match_exhaustive_search(seed):
    rng = np.random.default_rng(seed)
    size = int(rng.integers(1, 8))
    adjacency = np.triu(rng.random((size, size)) < rng.uniform(0.2, 0.9), 1)
    adjacency |= adjacency.T
    names = [f"group-{i}" for i in rng.permutation(size)]
    subsets = [
        set(subset)
        for length in range(1, size + 1)
        for subset in itertools.combinations(range(size), length)
        if all(adjacency[i, j] for i, j in itertools.combinations(subset, 2))
    ]
    expected = {
        frozenset(names[i] for i in subset)
        for subset in subsets
        if not any(subset < other for other in subsets)
    }

    cliques = plotting._find_maximal_cliques(
        pd.DataFrame(adjacency.astype(int), index=names, columns=names)
    )

    assert len(cliques) == len(expected)
    assert set(map(frozenset, cliques)) == expected


def draw_cd_diagram(ax, **options):
    ranks = {"a": 1.0, "b": 2.0, "c": 3.0}
    p_values = pd.DataFrame([[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1]], index=ranks, columns=ranks)
    return sp.critical_difference_diagram(ranks, p_values, ax=ax, **options)


def test_cd_diagram_label_props_can_set_the_label_color(axes):
    result = draw_cd_diagram(axes, label_props={"color": "red"})

    assert [label.get_color() for label in result["labels"]] == ["red"] * 3


@pytest.mark.parametrize("name", ["color", "c"])
@pytest.mark.parametrize(
    "colors",
    [
        {"color_palette": {"a": "red", "b": "green", "c": "blue"}},
        {"color_palette": ["red", "green", "blue"], "left_only": True},
        {
            "color_palette": {1: "red", 2: "green", 3: "blue"},
            "hue": {"a": 1, "b": 2, "c": 3},
        },
    ],
    ids=["dict", "list", "hue"],
)
def test_cd_diagram_elbow_color_leaves_the_palette_to_markers_and_labels(axes, colors, name):
    result = draw_cd_diagram(axes, elbow_props={name: "gray"}, **colors)

    assert [elbow.get_color() for elbow in result["elbows"]] == ["gray"] * 3
    assert [label.get_color() for label in result["labels"]] == ["red", "green", "blue"]
    for marker, color in zip(result["markers"], ["red", "green", "blue"]):
        np.testing.assert_array_equal(marker.get_facecolor(), [to_rgba(color)])


def test_cd_diagram_marker_props_accept_the_short_color_name(axes):
    result = draw_cd_diagram(axes, marker_props={"c": "red"})

    for marker in result["markers"]:
        np.testing.assert_array_equal(marker.get_facecolor(), [to_rgba("red")])


def test_cd_diagram_crossbar_props_accept_short_names(axes):
    result = draw_cd_diagram(axes, crossbar_props={"c": "red", "lw": 5}, cd=1.0)

    assert len(result["crossbars"]) == 1
    (crossbar,) = result["crossbars"][0]
    assert (crossbar.get_color(), crossbar.get_linewidth()) == ("red", 5)


@pytest.mark.parametrize("names", [("ha", "va"), ("horizontalalignment", "verticalalignment")])
def test_cd_diagram_label_props_set_the_alignment(axes, names):
    result = draw_cd_diagram(axes, label_props=dict(zip(names, ("center", "top"))))

    for label in result["labels"]:
        assert (label.get_ha(), label.get_va()) == ("center", "top")


@pytest.mark.parametrize("extra_colors", [0, 2])
@pytest.mark.parametrize("left_only", [False, True])
@pytest.mark.parametrize("count", [4, 5])
def test_cd_diagram_colors_and_places_groups_by_rank(count, left_only, extra_colors, axes):
    names = list("abcde")[:count]
    ranks = dict(zip(names, range(1, count + 1)))
    palette = ["red", "lime", "blue", "cyan", "black", "gray", "pink"][: count + extra_colors]
    matrix = pd.DataFrame(np.eye(count), index=names, columns=names)

    artists = sp.critical_difference_diagram(
        ranks, matrix, ax=axes, left_only=left_only, color_palette=palette, text_h_margin=0.25
    )

    split = count if left_only else (count + 1) // 2
    assert artists["crossbars"] == []
    drawn = {}
    for elbow, label in zip(artists["elbows"], artists["labels"]):
        name = next(name for name in names if name in label.get_text())
        drawn[name] = (to_rgba(elbow.get_color()), elbow.get_xydata().tolist(), label)
    for position, name in enumerate(names):
        color, line, label = drawn[name]
        on_left = position < split
        edge = 1 - 0.25 if on_left else count + 0.25
        depth = -1 - position if on_left else position - count
        assert color == to_rgba(palette[position])
        np.testing.assert_allclose(line, [[edge, depth], [position + 1, depth], [position + 1, 0]])
        assert label.get_position() == (edge, depth)
        assert label.get_ha() == ("right" if on_left else "left")
        rank = position + 1
        assert label.get_text() == (f"{name} ({rank})" if on_left else f"({rank}) {name}")


def test_cd_diagram_stacks_overlapping_crossbars_and_draws_the_scale(axes):
    names = list("abcde")
    matrix = pd.DataFrame(np.eye(5), index=names, columns=names)
    for first, second in [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e")]:
        matrix.loc[first, second] = matrix.loc[second, first] = 0.05

    artists = sp.critical_difference_diagram(
        dict(zip(names, [1.0, 2.0, 3.0, 4.0, 5.0])), matrix, cd=1.5, ax=axes
    )

    bars = [line.get_xydata().tolist() for (line,) in artists["crossbars"]]
    assert bars == [
        [[1, -1], [2, -1]],
        [[2, -2], [3, -2]],
        [[3, -1], [4, -1]],
        [[4, -2], [5, -2]],
    ]
    # Labels start below the lowest crossbar, split between the sides by default.
    positions = [label.get_position() for label in artists["labels"]]
    assert positions == [(0.99, -3), (0.99, -4), (0.99, -5), (5.01, -3), (5.01, -4)]
    for elbow, (edge, depth), rank in zip(artists["elbows"], positions, [1, 2, 3, 5, 4]):
        np.testing.assert_allclose(elbow.get_xydata(), [[edge, depth], [rank, depth], [rank, 0]])
    assert all(line.get_color() == "k" for (line,) in artists["crossbars"])
    scale = axes.lines[-1]
    np.testing.assert_allclose(scale.get_xydata(), [[1, 0.5], [2.5, 0.5]])
    caption = next(text for text in axes.texts if text.get_text() == "CD = 1.5")
    np.testing.assert_allclose(caption.get_position(), (1.75, 0.65))
    assert caption.get_ha() == "center"
