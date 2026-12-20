"""Worked examples printed by the authors of the methods and by NIST.

Expected numbers are copied from the cited source, so tolerances follow its rounding.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import scikit_posthocs as sp

NIST_CHARPY = {
    1: [
        67.4,
        65.5,
        72.0,
        73.6,
        65.2,
        67.0,
        66.3,
        67.9,
        65.8,
        69.9,
        64.5,
        66.0,
        66.8,
        67.0,
        69.9,
        70.1,
        69.7,
        68.3,
        67.0,
        68.2,
        65.0,
        66.6,
        65.4,
        68.1,
    ],
    2: [
        69.0,
        66.2,
        70.0,
        68.5,
        66.0,
        67.5,
        68.5,
        66.5,
        73.0,
        69.0,
        69.0,
        74.5,
        68.0,
        68.5,
        67.5,
        70.0,
        69.0,
        72.5,
        68.0,
        69.0,
        69.0,
        71.0,
        68.0,
        75.0,
        67.0,
    ],
    3: [
        73.0,
        78.9,
        75.0,
        72.3,
        72.4,
        74.1,
        72.0,
        72.0,
        70.9,
        74.5,
        72.0,
        72.5,
        72.4,
        74.0,
        75.0,
        70.9,
        70.9,
        76.6,
        74.2,
        69.5,
        68.8,
        68.5,
        70.1,
        73.0,
        70.9,
    ],
    4: [
        67.6,
        64.2,
        65.9,
        65.9,
        68.2,
        71.1,
        67.6,
        71.6,
        72.8,
        68.2,
        67.6,
        67.1,
        67.1,
        68.2,
        65.4,
        66.5,
        67.6,
        67.1,
        71.1,
        67.1,
        65.4,
        67.6,
        67.6,
        70.5,
        70.5,
    ],
}

DEMSAR_RANKS = [
    [4, 3, 2, 1],
    [1, 2, 3, 4],
    [4, 1, 2, 3],
    [4, 1, 3, 2],
    [4, 2, 3, 1],
    [1, 2.5, 4, 2.5],
    [3, 2, 4, 1],
    [2.5, 2.5, 4, 1],
    [4, 3, 2, 1],
    [2.5, 2.5, 2.5, 2.5],
    [4, 2.5, 1, 2.5],
    [3, 2, 4, 1],
    [4, 1, 2, 3],
    [3, 1, 4, 2],
]
DUNN_OCCUPATIONS = [
    np.repeat(np.arange(10, 80, 10), counts)
    for counts in (
        [3, 12, 10, 20, 47, 74, 62],
        [0, 4, 7, 10, 9, 12, 26],
        [1, 2, 4, 11, 10, 21, 38],
    )
]
QUADE_BLOCKS = np.transpose(
    [[52, 63, 45, 53, 47, 62, 49], [45, 79, 57, 51, 50, 72, 52], [38, 50, 39, 43, 56, 49, 40]]
)
LOTION_SALES = [
    [5, 4, 7, 10, 12],
    [1, 3, 1, 0, 2],
    [16, 12, 22, 22, 35],
    [5, 4, 3, 5, 4],
    [10, 9, 7, 13, 10],
    [19, 18, 28, 37, 58],
    [10, 7, 6, 8, 7],
]
GRASS_RANKS = [
    [4, 3, 2, 1],
    [4, 2, 3, 1],
    [3, 1.5, 1.5, 4],
    [3, 1, 2, 4],
    [4, 2, 1, 3],
    [2, 2, 2, 4],
    [1, 3, 2, 4],
    [2, 4, 1, 3],
    [3.5, 1, 2, 3.5],
    [4, 1, 3, 2],
    [4, 2, 3, 1],
    [3.5, 1, 2, 3.5],
]
DURBIN_DESIGN = pd.DataFrame(
    [
        *[(2, 1, 1), (3, 1, 2), (1, 1, 4), (3, 2, 2), (1, 2, 3), (2, 2, 5), (2, 3, 3)],
        *[(1, 3, 4), (3, 3, 6), (1, 4, 4), (2, 4, 5), (3, 4, 7), (3, 5, 1), (1, 5, 5)],
        *[(2, 5, 6), (3, 6, 2), (1, 6, 6), (2, 6, 7), (3, 7, 1), (1, 7, 3), (2, 7, 7)],
    ],
    columns=["rank", "block", "treatment"],
)
DURBIN_COLUMNS = {
    "y_col": "rank",
    "block_col": "block",
    "group_col": "treatment",
    "block_id_col": "block",
    "melted": True,
}
DEER_METABOLIC_RATES = [
    [36.0, 33.6, 26.9, 35.8, 30.1, 31.2, 35.3],
    [39.9, 29.1, 43.4],
    [44.6, 54.4, 48.2, 55.7, 50.0],
    [53.8, 53.9, 62.5, 46.6],
    [44.3, 34.1, 35.7, 35.6],
    [31.7, 22.1, 30.7],
]
LEUKOCYTE_RECEPTORS = [
    [3500, 3500, 3500, 4000, 4000, 4000, 4300, 4500, 4500, 4900, 5200, 6000, 6750, 8000],
    [5710, 6110, 8060, 8080, 11400],
    [2930, 3330, 3580, 3880, 4280, 5120],
    [6320, 6860, 11400, 14000],
    [3230, 3880, 7640, 7890, 8280, 16200, 18250, 29900],
]
ROSNER_SAMPLE = [
    *(-0.25, 0.68, 0.94, 1.15, 1.20, 1.26, 1.26, 1.34, 1.38, 1.43, 1.49, 1.49, 1.55, 1.56),
    *(1.58, 1.65, 1.69, 1.70, 1.76, 1.77, 1.81, 1.91, 1.94, 1.96, 1.99, 2.06, 2.09, 2.10),
    *(2.14, 2.15, 2.23, 2.24, 2.26, 2.35, 2.37, 2.40, 2.47, 2.54, 2.62, 2.64, 2.90, 2.92),
    *(2.92, 2.93, 3.21, 3.26, 3.30, 3.59, 3.68, 4.30, 4.64, 5.34, 5.42, 6.01),
]


def pairwise(result):
    return result.to_numpy()[np.triu_indices(len(result), 1)]


def significant_pairs(result, alpha=0.05):
    labels = result.columns
    return {
        (labels[i], labels[j])
        for i, j in zip(*np.triu_indices(len(labels), 1))
        if result.iloc[i, j] < alpha
    }


def normal_statistics(result):
    return stats.norm.isf(pairwise(result) / 2)


def t_statistics(result, df):
    return stats.t.isf(pairwise(result) / 2, df)


def centered_sample(mean, sd, size):
    scores = stats.norm.ppf((np.arange(size) + 0.5) / size)
    return mean + sd * scores / scores.std(ddof=1)


def test_demsar_2006_comparison_with_a_control():
    """Demsar (2006), p. 15; the printed 0.607 is 0.608 without intermediate rounding."""
    p_values = sp.posthoc_siegel_friedman(np.array(DEMSAR_RANKS)).to_numpy()[0, 1:]
    np.testing.assert_allclose(p_values, [0.019, 0.607, 0.016], atol=0.0015)


def test_demsar_2006_nemenyi_decisions():
    """Demsar (2006), p. 14."""
    result = sp.posthoc_nemenyi_friedman(np.array(DEMSAR_RANKS))
    assert significant_pairs(result, 0.05) == set()
    assert significant_pairs(result, 0.10) == {(0, 1), (0, 3)}


@pytest.mark.parametrize(
    ("first", "second", "statistic"),
    [([0], [1, 2], 1.46), ([0, 2], [1], 0.36), ([0], [2], 2.06)],
)
def test_dunn_1964_contrasts(first, second, statistic):
    """Dunn (1964), Table 4; she rounds before dividing."""
    samples = [
        np.concatenate([DUNN_OCCUPATIONS[group] for group in side]) for side in (first, second)
    ]
    actual = normal_statistics(sp.posthoc_dunn(samples))
    np.testing.assert_allclose(actual, statistic, atol=0.012)


def test_dunn_1964_contrast_with_joint_ranks():
    """Dunn (1964), Table 4, procedure I."""
    p_value = sp.posthoc_dunn(DUNN_OCCUPATIONS).iloc[0, 2]
    assert stats.norm.isf(p_value / 2) == pytest.approx(2.02, abs=0.005)


def test_quade_1979_statistic():
    """Quade (1979), p. 683; his W is the sum of squared pairwise statistics times 2 / k."""
    statistics = normal_statistics(sp.posthoc_quade(QUADE_BLOCKS, dist="normal"))
    assert np.sum(statistics**2) * 2 / 3 == pytest.approx(8.157, abs=5e-4)


def test_quade_1979_friedman_statistic():
    """Quade (1979), p. 683."""
    statistics = normal_statistics(sp.posthoc_siegel_friedman(QUADE_BLOCKS))
    assert np.sum(statistics**2) * 2 / 3 == pytest.approx(6.000, abs=5e-4)


@pytest.mark.parametrize(
    ("function", "blocks", "statistic"),
    [
        (sp.posthoc_quade, LOTION_SALES, 3.82925),
        (sp.posthoc_conover_friedman, GRASS_RANKS, 3.19219),
    ],
)
def test_conover_block_examples(function, blocks, statistic):
    """Conover (1999), printed by NIST Dataplot; F is the mean squared pairwise t."""
    blocks = np.array(blocks)
    df = (blocks.shape[0] - 1) * (blocks.shape[1] - 1)
    assert np.mean(t_statistics(function(blocks), df) ** 2) == pytest.approx(statistic, abs=1e-5)


def test_conover_durbin_example():
    """Conover (1999), p. 391, printed by NIST Dataplot: T1 = 12 and T2 = 8."""
    _, statistic, df = sp.test_durbin(DURBIN_DESIGN, **DURBIN_COLUMNS)
    assert (statistic, df) == (pytest.approx(12.0), 6)

    efficiency = 7 / 9
    t = t_statistics(sp.posthoc_durbin(DURBIN_DESIGN, **DURBIN_COLUMNS), df=8)
    assert np.mean(t**2) / efficiency == pytest.approx(8.0)


@pytest.mark.parametrize(
    ("function", "differences", "critical_differences"),
    [
        (
            sp.posthoc_conover,
            [18.82083, 47.56083, 4.98083, 28.74000, 13.83999, 42.58000],
            [12.60485] * 3 + [12.47556] * 3,
        ),
        (
            sp.posthoc_vanwaerden,
            [0.65906, 1.57550, 0.17816, 0.91644, 0.48089, 1.39733],
            [0.42803] * 3 + [0.42364] * 3,
        ),
    ],
)
def test_nist_charpy_multiple_comparisons(function, differences, critical_differences):
    """Multiple comparison tables printed by NIST Dataplot for SPLETT2.DAT."""
    df = 99 - 4
    expected = np.divide(differences, critical_differences) * stats.t.isf(0.025, df)
    actual = t_statistics(function(list(NIST_CHARPY.values())), df)
    np.testing.assert_allclose(actual, expected, rtol=5e-5)


@pytest.mark.parametrize(
    ("spanned", "critical_range"),
    [(2, 2.89), (3, 3.04), (4, 3.12), (5, 3.20), (6, 3.25), (7, 3.29)],
)
def test_duncan_1955_significant_ranges(spanned, critical_range):
    """Duncan (1955), p. 5, 5% level with 30 degrees of freedom."""
    unit_variance = np.array([-1, 1, -1, 1]) * np.sqrt(3 / 4)
    means = np.r_[np.linspace(0, critical_range / 2, spanned), np.linspace(50, 60, 10 - spanned)]
    result = sp.posthoc_duncan([unit_variance + mean for mean in means])
    assert result.iloc[0, spanned - 1] == pytest.approx(0.05, abs=0.001)


@pytest.mark.parametrize(("alternative", "critical_t"), [("two-sided", 2.88), ("greater", 2.42)])
def test_dunnett_critical_values(alternative, critical_t):
    """Dunnett's 5% table values for three treatments and 8 degrees of freedom."""
    unit_variance = np.array([-1.0, 0.0, 1.0])
    treated = unit_variance + critical_t * np.sqrt(2 / 3)
    data = pd.DataFrame(
        {
            "value": np.concatenate([unit_variance, treated, unit_variance, unit_variance]),
            "group": np.repeat(["control", "a", "b", "c"], 3),
        }
    )
    result = sp.posthoc_dunnett(
        data, val_col="value", group_col="group", control="control", alternative=alternative
    )
    assert result.loc["control", "a"] == pytest.approx(0.05, abs=0.001)


@pytest.mark.parametrize("function", [sp.posthoc_tukey, sp.posthoc_tukey_hsd])
def test_nist_tukey_example(function):
    """NIST/SEMATECH e-Handbook, 7.4.7.1: every confidence interval is 2.09 wide on each side."""
    samples = [
        [6.9, 5.4, 5.8, 4.6, 4.0],
        [8.3, 6.8, 7.8, 9.2, 6.5],
        [8.0, 10.5, 8.1, 6.9, 9.3],
        [5.8, 3.8, 6.1, 5.6, 6.2],
    ]
    result = function(samples)
    means = np.mean(samples, axis=1)
    differences = np.abs(np.subtract.outer(means, means))[np.triu_indices(4, 1)]
    ranges = stats.studentized_range.isf(pairwise(result), 4, 16)
    half_widths = stats.studentized_range.isf(0.05, 4, 16) * differences / ranges
    np.testing.assert_allclose(half_widths, 2.09, atol=0.005)
    assert np.flatnonzero(pairwise(result) > 0.05).tolist() == [2, 3]


def test_howell_games_howell_decisions():
    """D. C. Howell, data of Solomon et al. (1996).

    His critical differences miss a factor of 1 / sqrt(2), which does not change his decisions.
    """
    summaries = {
        "action": (13.7, 8.8, 90),
        "contemplation": (16.6, 5.2, 37),
        "precontemplation": (24.8, 13.3, 69),
        "preparation": (28.8, 12.2, 153),
    }
    data = pd.concat(
        pd.DataFrame({"stage": stage, "cigarettes": centered_sample(*summary)})
        for stage, summary in summaries.items()
    )
    result = sp.posthoc_games_howell(data, val_col="cigarettes", group_col="stage")
    assert significant_pairs(result) == {
        ("action", "precontemplation"),
        ("action", "preparation"),
        ("contemplation", "precontemplation"),
        ("contemplation", "preparation"),
    }


def test_page_example():
    """Conover (1999), pp. 380-381, printed by NIST Dataplot: L = 401.5, z = 2.9345.

    The package also applies a continuity correction of 0.5 to L.
    """
    conditions = [
        [79, 78, 72, 66, 75, 64, 68, 70],
        [76, 76, 74, 65, 75, 66, 70, 72],
        [77, 76, 77, 68, 72, 65, 68, 78],
        [84, 80, 78, 72, 74, 69, 74, 76],
        [82, 80, 75, 65, 77, 68, 70, 77],
    ]
    _, statistic = sp.test_page(np.transpose(conditions), alternative="greater")
    uncorrected = statistic + 0.5 / np.sqrt(200)
    assert uncorrected == pytest.approx(2.9345, abs=5e-5)


@pytest.mark.parametrize(
    ("peak", "statistic", "p_value"),
    [(1, 1.768, 0.03856), (2, 3.807, 0.00007), (3, 4.185, 0.00001), (4, 2.373, 0.00882)],
)
def test_mack_wolfe_deer_example(peak, statistic, p_value):
    """Data of Hollander & Wolfe (1999), Table 6.8; results of S. Sawyer's Umbrellas2 program."""
    actual_p, actual_statistic = sp.test_mackwolfe(DEER_METABOLIC_RATES, p=peak)
    assert actual_statistic == pytest.approx(statistic, abs=5e-4)
    assert actual_p == pytest.approx(p_value, abs=6e-6)


def test_dscf_leukocyte_example():
    """Data of Hollander & Wolfe (1999), Table 6.4; z values of S. Sawyer's program."""
    z = np.array([2.788, 1.655, 2.667, 1.984, 2.739, 0.861, 0.439, 2.558, 2.132, 0.340])
    actual = stats.studentized_range.isf(pairwise(sp.posthoc_dscf(LEUKOCYTE_RECEPTORS)), 5, np.inf)
    np.testing.assert_allclose(actual / np.sqrt(2), z, atol=6e-4)


def test_rosner_example():
    """NIST/SEMATECH e-Handbook, 1.3.5.17.3: three outliers."""
    kept = sp.outliers_gesd(ROSNER_SAMPLE, 10)
    np.testing.assert_array_equal(kept, ROSNER_SAMPLE[:-3])
