import os
import sys
import unittest
import warnings
import inspect
from itertools import permutations
from unittest.mock import patch
import matplotlib as mpl
import scikit_posthocs._posthocs as sp
import scikit_posthocs._omnibus as som
import scikit_posthocs._outliers as so
import scikit_posthocs._plotting as splt
import scikit_posthocs._global as spg
import scikit_posthocs._grouping as spg2
import numpy as np
import pandas as pd
import matplotlib.axes as ma
from pandas import DataFrame, Series
from tests._adjustment_reference import reference_adjustment
from tests._datasets import exercise
from tests._statistical_references import ordered_range_sf

if os.environ.get("DISPLAY", "") == "":
    print("No display found. Using non-interactive Agg backend")
    mpl.use("Agg")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


class TestPosthocs(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())

    # Global tests
    def test_global_simes_test(self):
        a = np.array([0.9, 0.1, 0.01, 0.99, 1.0, 0.02, 0.04])
        result = spg.global_simes_test(a)
        self.assertAlmostEqual(result, 0.07)

    def test_global_f_test(self):
        a = np.array([0.9, 0.1, 0.01, 0.99, 1.0, 0.02, 0.04])
        result = spg.global_f_test(a)
        self.assertAlmostEqual(result, 0.01294562)
        # stat=True returns (p_value, t_stat).
        result_p, t_stat = spg.global_f_test(a, stat=True)
        self.assertAlmostEqual(result_p, 0.01294562)
        self.assertGreater(t_stat, 0)

    # Plotting tests
    def test_sign_array(self):
        p_values = np.array(
            [
                [0.0, 0.00119517, 0.00278329],
                [0.00119517, 0.0, 0.18672227],
                [0.00278329, 0.18672227, 0.0],
            ]
        )
        test_results = splt.sign_array(p_values)
        correct_results = np.array([[-1, 1, 1], [1, -1, 0], [1, 0, -1]])
        self.assertTrue(np.all(test_results == correct_results))

    def test_sign_table(self):
        p_values = np.array(
            [
                [1.0, 0.00119517, 0.00278329],
                [0.00119517, 1.0, 0.18672227],
                [0.00278329, 0.18672227, 1.0],
            ]
        )

        correct_results = np.array(
            [["-", "**", "**"], ["**", "-", "NS"], ["**", "NS", "-"]], dtype=object
        )
        correct_resultsl = np.array(
            [["-", "", ""], ["**", "-", ""], ["**", "NS", "-"]], dtype=object
        )
        correct_resultsu = np.array(
            [["-", "**", "**"], ["", "-", "NS"], ["", "", "-"]], dtype=object
        )

        with self.assertRaises(ValueError):
            splt.sign_table(p_values, lower=False, upper=False)

        self.assertTrue(
            np.all(splt.sign_table(p_values, lower=False, upper=True) == correct_resultsu)
        )
        self.assertTrue(
            np.all(splt.sign_table(p_values, lower=True, upper=False) == correct_resultsl)
        )
        self.assertTrue(
            np.all(splt.sign_table(p_values, lower=True, upper=True) == correct_results)
        )

    def test_sign_plot(self):
        x = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1]])
        a = splt.sign_plot(x, flat=True, labels=False)
        with self.assertRaises(ValueError):
            splt.sign_plot(x.astype(float), flat=True, labels=False)
        self.assertTrue(isinstance(a, ma._axes.Axes))

    def test_sign_plot_nonflat(self):
        x = np.array(
            [
                [1.0, 0.00119517, 0.00278329],
                [0.00119517, 1.0, 0.18672227],
                [0.00278329, 0.18672227, 1.0],
            ]
        )
        a, cbar = splt.sign_plot(x, cbar=True, labels=False)

        with self.assertRaises(ValueError):
            splt.sign_plot(x, cmap=[1, 1], labels=False)
        with self.assertRaises(ValueError):
            splt.sign_plot(x.astype(np.int64), labels=False)

        self.assertTrue(
            isinstance(a, ma._axes.Axes) and isinstance(cbar, mpl.colorbar.ColorbarBase)
        )

    def test_find_maximal_cliques_input_validation(self):
        with self.assertRaisesRegex(ValueError, ".*indices do not match"):
            splt._find_maximal_cliques(
                DataFrame(
                    [[0, 1], [1, 0]],
                    index=["a", "b"],
                    columns=["b", "a"],
                )
            )
        with self.assertRaises(ValueError, msg="Input matrix must be binary"):
            splt._find_maximal_cliques(DataFrame([[0, 3], [3, 0]]))
        with self.assertRaisesRegex(ValueError, ".*empty and symmetric"):
            splt._find_maximal_cliques(DataFrame())
        with self.assertRaisesRegex(ValueError, ".*empty and symmetric"):
            splt._find_maximal_cliques(DataFrame([[1, 0], [1, 0]]))

    def test_find_maximal_cliques_1x1(self):
        adj_matrix = DataFrame([[0]], columns=["a"], index=["a"])
        expected = [{"a"}]
        self.assertEqual(splt._find_maximal_cliques(adj_matrix), expected)

    def test_find_maximal_cliques_2x2(self):
        adj_matrix = DataFrame(
            [[0, 1], [1, 0]],
            columns=["a", "b"],
            index=["a", "b"],
        )
        expected = [{"a", "b"}]
        self.assertEqual(splt._find_maximal_cliques(adj_matrix), expected)

    def test_find_maximal_cliques_3x3(self):
        adj_matrix = DataFrame(
            [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
            columns=["a", "b", "c"],
            index=["a", "b", "c"],
        )
        expected = [{"a", "c"}, {"b"}]
        self.assertEqual(
            set(map(frozenset, splt._find_maximal_cliques(adj_matrix))),
            set(map(frozenset, expected)),
        )

    def test_find_maximal_cliques_6x6(self):
        adj_matrix = DataFrame(
            [
                [0, 1, 0, 0, 0, 0],
                [1, 0, 1, 1, 1, 0],
                [0, 1, 0, 1, 1, 0],
                [0, 1, 1, 0, 1, 0],
                [0, 1, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
        )
        expected = [{0, 1}, {1, 2, 3, 4}, {5}]
        self.assertEqual(
            set(map(frozenset, splt._find_maximal_cliques(adj_matrix))),
            set(map(frozenset, expected)),
        )

    def test_cd_diagram_number_of_artists(self):
        index = list("abcdef")
        ranks = Series([2.1, 1.2, 4.5, 3.2, 5.7, 6.5], index=index)
        sig_matrix = DataFrame(
            [
                [0.08, 0.08, 0.01, 0.01, 0.01, 0.01],
                [0.08, 0.08, 0.08, 0.08, 0.08, 0.01],
                [0.01, 0.08, 0.08, 0.08, 0.08, 0.01],
                [0.01, 0.08, 0.08, 0.08, 0.08, 0.01],
                [0.01, 0.08, 0.08, 0.08, 0.08, 0.01],
                [0.01, 0.01, 0.01, 0.01, 0.01, 0.08],
            ],
            index=index,
            columns=index,
        )

        output = splt.critical_difference_diagram(ranks, sig_matrix)
        self.assertEqual(len(output["markers"]), len(ranks))
        self.assertEqual(len(output["elbows"]), len(ranks))
        self.assertEqual(len(output["labels"]), len(ranks))
        self.assertEqual(len(output["crossbars"]), 2)

    # Outliers tests
    def test_outliers_iqr(self):
        x = np.array([4, 5, 6, 10, 12, 4, 3, 1, 2, 3, 23, 5, 3])

        x_filtered = np.array([4, 5, 6, 10, 4, 3, 1, 2, 3, 5, 3])
        indices = np.delete(np.arange(13), [4, 10])
        outliers_indices = np.array([4, 10])
        outliers = np.array([12, 23])

        test_outliers = so.outliers_iqr(x, ret="outliers")
        test_outliers_indices = so.outliers_iqr(x, ret="outliers_indices")
        test_indices = so.outliers_iqr(x, ret="indices")
        test_filtered = so.outliers_iqr(x, ret="filtered")

        self.assertTrue(
            np.all(test_outliers == outliers)
            and np.all(test_outliers_indices == outliers_indices)
            and np.all(test_indices == indices)
            and np.all(test_filtered == x_filtered)
        )

    def test_outliers_grubbs(self):
        x = np.array([199.31, 199.53, 200.19, 200.82, 201.92, 201.95, 202.18, 245.57])
        test_results = so.outliers_grubbs(x)
        correct_results = np.array([199.31, 199.53, 200.19, 200.82, 201.92, 201.95, 202.18])
        self.assertTrue(so.outliers_grubbs(x, hypo=True))
        self.assertTrue(np.all(test_results == correct_results))

    def test_outliers_tietjen(self):
        x = np.array(
            [
                -1.40,
                -0.44,
                -0.30,
                -0.24,
                -0.22,
                -0.13,
                -0.05,
                0.06,
                0.10,
                0.18,
                0.20,
                0.39,
                0.48,
                0.63,
                1.01,
            ]
        )
        test_results = so.outliers_tietjen(x, 2)
        correct_results = np.array(
            [
                -0.44,
                -0.3,
                -0.24,
                -0.22,
                -0.13,
                -0.05,
                0.06,
                0.1,
                0.18,
                0.2,
                0.39,
                0.48,
                0.63,
            ]
        )
        self.assertTrue(so.outliers_tietjen(x, 2, hypo=True))
        self.assertTrue(np.all(test_results == correct_results))

    def test_outliers_tietjen_matches_seeded_scalar_reference(self):
        x = np.array([-8.0, -0.7, -0.3, -0.1, 0.0, 0.2, 0.4, 0.8, 9.0])
        k = 2

        def statistic(values):
            mean = values.mean()
            ordered = values[np.abs(values - mean).argsort()]
            kept = ordered[:-k]
            return np.sum((kept - kept.mean()) ** 2) / np.sum((ordered - mean) ** 2)

        np.random.seed(12345)
        observed = statistic(x)
        simulated = np.array([statistic(np.random.normal(size=x.size)) for _ in range(10000)])
        expected = observed < np.percentile(simulated, 5.0)
        expected_next = np.random.random(8)

        np.random.seed(12345)
        actual = so.outliers_tietjen(x, k, hypo=True)
        actual_next = np.random.random(8)

        self.assertEqual(actual, expected)
        np.testing.assert_array_equal(actual_next, expected_next)

    def test_outliers_gesd(self):
        x = np.array(
            [
                -0.25,
                0.68,
                0.94,
                1.15,
                1.2,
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
                1.7,
                1.76,
                1.77,
                1.81,
                1.91,
                1.94,
                1.96,
                1.99,
                2.06,
                2.09,
                2.1,
                2.14,
                2.15,
                2.23,
                2.24,
                2.26,
                2.35,
                2.37,
                2.4,
                2.47,
                2.54,
                2.62,
                2.64,
                2.9,
                2.92,
                2.92,
                2.93,
                3.21,
                3.26,
                3.3,
                3.59,
                3.68,
                4.3,
                4.64,
                5.34,
                5.42,
                6.01,
            ]
        )
        correct_mask = np.zeros_like(x, dtype=bool)
        correct_mask[-3:] = True
        test_results = so.outliers_gesd(x, 5)
        test_mask_results = so.outliers_gesd(x, 5, hypo=True)
        correct_results = np.array(
            [
                -0.25,
                0.68,
                0.94,
                1.15,
                1.2,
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
                1.7,
                1.76,
                1.77,
                1.81,
                1.91,
                1.94,
                1.96,
                1.99,
                2.06,
                2.09,
                2.1,
                2.14,
                2.15,
                2.23,
                2.24,
                2.26,
                2.35,
                2.37,
                2.4,
                2.47,
                2.54,
                2.62,
                2.64,
                2.9,
                2.92,
                2.92,
                2.93,
                3.21,
                3.26,
                3.3,
                3.59,
                3.68,
                4.3,
                4.64,
            ]
        )
        self.assertTrue(isinstance(so.outliers_gesd(x, 5, report=True), np.ndarray))
        self.assertTrue(np.array_equal(test_results, correct_results))
        self.assertTrue(np.array_equal(test_mask_results, correct_mask))
        self.assertTrue(
            np.array_equal(so.outliers_gesd(correct_results, 5, hypo=False), correct_results)
        )
        self.assertTrue(
            np.array_equal(
                so.outliers_gesd(correct_results, 5, hypo=True),
                np.zeros_like(correct_results, dtype=bool),
            )
        )

    # Statistical tests
    df = exercise()
    df[df.columns[df.dtypes == "category"]] = df[df.columns[df.dtypes == "category"]].astype(object)
    df_bn = np.array([[4, 3, 4, 4, 5, 6, 3], [1, 2, 3, 5, 6, 7, 7], [1, 2, 6, 4, 1, 5, 1]])

    # DataFrame conversion tests
    def test_convert_to_block_df(self):
        a = np.array(
            [
                [0, 0, 0, 4],
                [1, 1, 0, 1],
                [2, 2, 0, 1],
                [0, 0, 1, 3],
                [1, 1, 1, 2],
                [2, 2, 1, 2],
                [0, 0, 2, 4],
                [1, 1, 2, 3],
                [2, 2, 2, 6],
                [0, 0, 3, 4],
                [1, 1, 3, 5],
                [2, 2, 3, 4],
                [0, 0, 4, 5],
                [1, 1, 4, 6],
                [2, 2, 4, 1],
                [0, 0, 5, 6],
                [1, 1, 5, 7],
                [2, 2, 5, 5],
                [0, 0, 6, 3],
                [1, 1, 6, 7],
                [2, 2, 6, 1],
            ],
            dtype=float,
        )
        df_a = DataFrame(a, columns=["blk_col", "blk_id_col", "grp_col", "y_col"])

        result = sp.posthoc_nemenyi_friedman(
            a, y_col=3, group_col=2, block_col=0, block_id_col=1, melted=True
        )[0].values
        result2 = sp.posthoc_nemenyi_friedman(self.df_bn)[0].values
        result3 = sp.posthoc_nemenyi_friedman(
            df_a,
            y_col="y_col",
            group_col="grp_col",
            block_col="blk_col",
            block_id_col="blk_id_col",
            melted=True,
        )[0].values
        self.assertTrue(np.allclose(result, result2))
        self.assertTrue(np.allclose(result, result3))
        self.assertTrue(np.allclose(result2, result3))

    # Omnibox tests
    def test_osrt(self):
        df = DataFrame(dict(zip(["a", "b", "c"], self.df_bn.tolist()))).melt()
        p, stat, _ = som.test_osrt(df, val_col="value", group_col="variable")
        # PMCMRplus::osrtTest h-value
        self.assertTrue(np.allclose(stat, 0.3849002))
        self.assertTrue(np.allclose(p, ordered_range_sf(stat, [7, 7, 7], 18), atol=1.0e-3))

    def test_durbin(self):
        r_result = np.array([0.205758, 8.468354, 6])
        result = som.test_durbin(self.df_bn)
        self.assertTrue(np.allclose(result, r_result))

    def test_mackwolfe(self):
        x = [
            [22, 23, 35],
            [60, 59, 54],
            [98, 78, 50],
            [60, 82, 59],
            [22, 44, 33],
            [23, 21, 25],
        ]
        result, _ = som.test_mackwolfe(x, p=2)
        result_at_zero, _ = som.test_mackwolfe(x, p=0)
        with self.assertRaisesRegex(ValueError, "p must be between 0 and 5; got 20"):
            som.test_mackwolfe(x, p=20)
        self.assertTrue(np.allclose(result, 0.0006812725))
        self.assertTrue(np.isfinite(result_at_zero))

    def test_mackwolfe_nperm(self):
        x = [
            [22, 23, 35],
            [60, 59, 54],
            [98, 78, 50],
            [60, 82, 59],
            [22, 44, 33],
            [23, 21, 25],
        ]
        _, stat = som.test_mackwolfe(x, n_perm=50)
        self.assertTrue(np.allclose(stat, 3.2024699769846983))

    # Post hoc tests
    def test_posthoc_anderson(self):
        from scipy import stats

        r_results = np.array(
            [
                [1, 1.35079e-02, 8.64418e-09],
                [1.35079e-02, 1, 1.644534e-05],
                [8.64418e-09, 1.644534e-05, 1],
            ]
        )

        original_method = stats.PermutationMethod
        seed_key = (
            "rng" if "rng" in inspect.signature(original_method).parameters else "random_state"
        )

        def seeded_method():
            return original_method(**{seed_key: np.random.default_rng(1)})

        # The wrapper estimates p-values by permutation, unlike the R reference;
        # fix the draws rather than relying on RNG state left by earlier tests.
        with patch.object(stats, "PermutationMethod", seeded_method):
            results = sp.posthoc_anderson(
                self.df, val_col="pulse", group_col="kind", p_adjust="holm"
            )
        self.assertTrue(np.allclose(results.values, r_results, atol=3.0e-3))

    def test_posthoc_conover(self):
        r_results = np.array(
            [
                [1, 9.354690e-11, 1.131263e-02],
                [9.354690e-11, 1, 5.496288e-06],
                [1.131263e-02, 5.496288e-06, 1],
            ]
        )

        results = sp.posthoc_conover(
            self.df, val_col="pulse", group_col="kind", p_adjust="holm"
        ).values
        self.assertTrue(np.allclose(results, r_results))

    def test_posthoc_dunn(self):
        r_results = np.array(
            [
                [1, 9.570998e-09, 4.390066e-02],
                [9.570998e-09, 1, 1.873208e-04],
                [4.390066e-02, 1.873208e-04, 1],
            ]
        )

        results = sp.posthoc_dunn(
            self.df, val_col="pulse", group_col="kind", p_adjust="holm"
        ).values
        self.assertTrue(np.allclose(results, r_results))

    def test_posthoc_nemenyi(self):
        r_results = np.array(
            [
                [1, 2.431833e-08, 1.313107e-01],
                [2.431833e-08, 1, 4.855675e-04],
                [1.313107e-01, 4.855675e-04, 1],
            ]
        )

        results = sp.posthoc_nemenyi(self.df, val_col="pulse", group_col="kind").values
        self.assertTrue(np.allclose(results, r_results))

    def test_posthoc_nemenyi_tukey(self):
        r_results = np.array(
            [
                [1, 9.793203e-09, 1.088785e-01],
                [9.793203e-09, 1, 0.0002789016],
                [1.088785e-01, 0.0002789016, 1],
            ]
        )

        results = sp.posthoc_nemenyi(
            self.df, val_col="pulse", group_col="kind", dist="tukey"
        ).values
        np.testing.assert_allclose(results, r_results, rtol=1e-5, atol=0)

    def test_posthoc_nemenyi_tukey_warns_on_ties(self):
        data = [[1, 1, 2], [2, 3, 3], [4, 4, 5]]
        message = "Ties are present; Tukey p-values are not corrected for ties"
        with self.assertWarnsRegex(UserWarning, message):
            sp.posthoc_nemenyi(data, dist="tukey")

    def test_posthoc_nemenyi_tukey_no_warning_without_ties(self):
        data = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sp.posthoc_nemenyi(data, dist="tukey")

    def test_rank_posthocs_preserve_unsorted_group_alignment(self):
        data = DataFrame(
            {
                "group": ["z", "a", "m"] * 6,
                "value": [
                    1.0,
                    2.0,
                    1.0,
                    2.0,
                    3.0,
                    4.0,
                    3.0,
                    np.nan,
                    5.0,
                    4.0,
                    6.0,
                    7.0,
                    5.0,
                    7.0,
                    9.0,
                    6.0,
                    8.0,
                    10.0,
                ],
            }
        )
        encounter_order = ["z", "a", "m"]

        for function, kwargs in (
            (sp.posthoc_conover, {"p_adjust": "holm"}),
            (sp.posthoc_dunn, {"p_adjust": "holm"}),
            (sp.posthoc_nemenyi, {"dist": "chi"}),
            (sp.posthoc_nemenyi, {"dist": "tukey"}),
        ):
            with self.subTest(function=function.__name__, kwargs=kwargs):
                unsorted = function(data, val_col="value", group_col="group", sort=False, **kwargs)
                sorted_result = function(
                    data, val_col="value", group_col="group", sort=True, **kwargs
                ).loc[encounter_order, encounter_order]

                self.assertEqual(list(unsorted.index), encounter_order)
                self.assertEqual(list(unsorted.columns), encounter_order)
                np.testing.assert_allclose(unsorted, sorted_result, equal_nan=True)

    def test_parametric_posthocs_preserve_unsorted_group_alignment(self):
        data = DataFrame(
            {
                "group": ["z", "a", "m"] * 6,
                "value": [
                    1.0,
                    2.0,
                    1.0,
                    2.0,
                    3.0,
                    4.0,
                    3.0,
                    5.0,
                    5.0,
                    4.0,
                    6.0,
                    7.0,
                    5.0,
                    7.0,
                    9.0,
                    6.0,
                    8.0,
                    10.0,
                ],
            }
        )
        encounter_order = ["z", "a", "m"]

        for function, kwargs in (
            (sp.posthoc_scheffe, {}),
            (sp.posthoc_tamhane, {}),
            (sp.posthoc_games_howell, {}),
            (sp.posthoc_dunnett_t3, {}),
            (sp.posthoc_lsd, {"p_adjust": "holm"}),
            (sp.posthoc_snk, {}),
            (sp.posthoc_duncan, {}),
        ):
            with self.subTest(function=function.__name__):
                unsorted = function(data, val_col="value", group_col="group", sort=False, **kwargs)
                sorted_result = function(
                    data, val_col="value", group_col="group", sort=True, **kwargs
                ).loc[encounter_order, encounter_order]

                self.assertEqual(list(unsorted.index), encounter_order)
                self.assertEqual(list(unsorted.columns), encounter_order)
                np.testing.assert_allclose(unsorted, sorted_result, rtol=1e-12, equal_nan=True)

    def test_posthoc_nemenyi_friedman(self):
        p_results = np.array(
            [
                [
                    1.0,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                ],
                [
                    0.9999999,
                    1.0,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                ],
                [
                    0.8414506,
                    0.8833015,
                    1.0,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                ],
                [0.9177741, 0.9449086, 0.9999962, 1.0, np.nan, np.nan, np.nan],
                [0.9177741, 0.9449086, 0.9999962, 1.0000000, 1.0, np.nan, np.nan],
                [0.2147827, 0.2597539, 0.9449086, 0.8833015, 0.8833015, 1.0, np.nan],
                [0.9976902, 0.9991770, 0.9888953, 0.9976902, 0.9976902, 0.5511935, 1.0],
            ]
        )
        tri_upper = np.triu_indices(p_results.shape[0], 1)
        p_results[tri_upper] = np.transpose(p_results)[tri_upper]
        results = sp.posthoc_nemenyi_friedman(self.df_bn)
        self.assertTrue(np.allclose(results, p_results))

    def test_posthoc_conover_friedman(self):
        results = sp.posthoc_conover_friedman(self.df_bn, p_adjust="bonferroni")
        p_results = (
            np.array(
                [
                    [1.0000000, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                    [0.9147508, 1.00000000, np.nan, np.nan, np.nan, np.nan, np.nan],
                    [0.1518030, 0.18071036, 1.0000000, np.nan, np.nan, np.nan, np.nan],
                    [
                        0.2140927,
                        0.25232845,
                        0.8305955,
                        1.000000,
                        np.nan,
                        np.nan,
                        np.nan,
                    ],
                    [
                        0.2140927,
                        0.25232845,
                        0.8305955,
                        1.000000,
                        1.000000,
                        np.nan,
                        np.nan,
                    ],
                    [
                        0.0181602,
                        0.02222747,
                        0.2523284,
                        0.1807104,
                        0.1807104,
                        1.00009000,
                        np.nan,
                    ],
                    [
                        0.5242303,
                        0.59465124,
                        0.3989535,
                        0.5242303,
                        0.5242303,
                        0.05991984,
                        1.000000,
                    ],
                ]
            )
            * 21
        )
        p_results[p_results > 1] = 1.0
        tri_upper = np.triu_indices(p_results.shape[0], 1)
        p_results[tri_upper] = np.transpose(p_results)[tri_upper]
        np.fill_diagonal(p_results, 1)
        self.assertTrue(np.allclose(results, p_results))

    def test_posthoc_conover_friedman_tukey(self):
        results = sp.posthoc_conover_friedman(self.df_bn, p_adjust="single-step")
        p_results = np.array(
            [
                [1.00000000, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                [0.99999986, 1.0000000, np.nan, np.nan, np.nan, np.nan, np.nan],
                [0.72638075, 0.7905289, 1.0000000, np.nan, np.nan, np.nan, np.nan],
                [0.84667448, 0.8934524, 0.9999910, 1.0000000, np.nan, np.nan, np.nan],
                [
                    0.84667448,
                    0.8934524,
                    0.9999910,
                    1.0000000,
                    1.0000000,
                    np.nan,
                    np.nan,
                ],
                [
                    0.09013677,
                    0.1187580,
                    0.8934524,
                    0.7905289,
                    0.7905289,
                    1.0000000,
                    np.nan,
                ],
                [
                    0.99482447,
                    0.9981178,
                    0.9763466,
                    0.9948245,
                    0.9948245,
                    0.3662675,
                    1.000000,
                ],
            ]
        )
        tri_upper = np.triu_indices(p_results.shape[0], 1)
        p_results[tri_upper] = np.transpose(p_results)[tri_upper]
        np.fill_diagonal(p_results, 1)
        self.assertTrue(np.allclose(results, p_results, atol=1e-3))

    def test_posthoc_conover_friedman_non_melted(self):
        df = DataFrame(self.df_bn)
        results = sp.posthoc_conover_friedman(df, melted=False)
        p_results = np.array(
            [
                [1.0000000, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                [0.9147508, 1.00000000, np.nan, np.nan, np.nan, np.nan, np.nan],
                [0.1518030, 0.18071036, 1.0000000, np.nan, np.nan, np.nan, np.nan],
                [0.2140927, 0.25232845, 0.8305955, 1.000000, np.nan, np.nan, np.nan],
                [0.2140927, 0.25232845, 0.8305955, 1.000000, 1.000000, np.nan, np.nan],
                [
                    0.0181602,
                    0.02222747,
                    0.2523284,
                    0.1807104,
                    0.1807104,
                    1.00009000,
                    np.nan,
                ],
                [
                    0.5242303,
                    0.59465124,
                    0.3989535,
                    0.5242303,
                    0.5242303,
                    0.05991984,
                    1.000000,
                ],
            ]
        )
        tri_upper = np.triu_indices(p_results.shape[0], 1)
        p_results[tri_upper] = np.transpose(p_results)[tri_upper]
        np.fill_diagonal(p_results, 1)
        self.assertTrue(np.allclose(results, p_results))

    def test_dense_friedman_paths_match_melted_tied_data(self):
        wide = DataFrame(
            [
                [1.0, 1.0, 3.0],
                [2.0, 4.0, 4.0],
                [5.0, 3.0, 1.0],
                [2.0, 2.0, 2.0],
                [7.0, 6.0, 8.0],
            ],
            columns=["z", "a", "m"],
            index=["b4", "b1", "b5", "b2", "b3"],
        )
        melted = wide.copy()
        melted.index.name = "block"
        melted = melted.reset_index()
        melted["block_id"] = np.arange(wide.shape[0])
        melted = melted.melt(id_vars=["block", "block_id"], var_name="group", value_name="value")

        dense_nemenyi = sp.posthoc_nemenyi_friedman(wide)
        melted_nemenyi = sp.posthoc_nemenyi_friedman(
            melted,
            y_col="value",
            group_col="group",
            block_col="block",
            block_id_col="block_id",
            melted=True,
        ).loc[wide.columns, wide.columns]
        np.testing.assert_allclose(dense_nemenyi, melted_nemenyi, rtol=1e-13)

        for adjustment in (None, "holm", "single-step"):
            with self.subTest(adjustment=adjustment):
                dense = sp.posthoc_conover_friedman(wide, p_adjust=adjustment)
                long = sp.posthoc_conover_friedman(
                    melted,
                    y_col="value",
                    group_col="group",
                    block_col="block",
                    block_id_col="block_id",
                    melted=True,
                    p_adjust=adjustment,
                ).loc[wide.columns, wide.columns]
                np.testing.assert_allclose(dense, long, rtol=1e-13)

        pairwise_functions = (
            (sp.posthoc_siegel_friedman, {"p_adjust": "holm"}),
            (sp.posthoc_miller_friedman, {}),
            (sp.posthoc_durbin, {"p_adjust": "holm"}),
            (sp.posthoc_quade, {"dist": "t", "p_adjust": "holm"}),
            (sp.posthoc_quade, {"dist": "normal"}),
        )
        for function, kwargs in pairwise_functions:
            with self.subTest(function=function.__name__, kwargs=kwargs):
                dense = function(wide, **kwargs)
                long = function(
                    melted,
                    y_col="value",
                    group_col="group",
                    block_col="block",
                    block_id_col="block_id",
                    melted=True,
                    **kwargs,
                ).loc[wide.columns, wide.columns]
                np.testing.assert_allclose(dense, long, rtol=1e-13)

        for alternative in ("two-sided", "less", "greater"):
            with self.subTest(function="posthoc_demsar", alternative=alternative):
                dense = sp.posthoc_demsar(
                    wide,
                    control="a",
                    alternative=alternative,
                    p_adjust="holm",
                    to_matrix=False,
                )
                long = sp.posthoc_demsar(
                    melted,
                    y_col="value",
                    group_col="group",
                    block_col="block",
                    block_id_col="block_id",
                    control="a",
                    alternative=alternative,
                    p_adjust="holm",
                    melted=True,
                    to_matrix=False,
                )
                pd.testing.assert_series_equal(dense, long)

        omnibus_melted = melted.copy()
        omnibus_melted["block"] = omnibus_melted["block_id"]
        dense_durbin = som.test_durbin(wide.to_numpy(), sort=False)
        long_durbin = som.test_durbin(
            omnibus_melted,
            y_col="value",
            group_col="group",
            block_col="block",
            block_id_col="block_id",
            melted=True,
            sort=False,
        )
        np.testing.assert_allclose(dense_durbin, long_durbin, rtol=1e-13)

        for alternative in ("two-sided", "less", "greater"):
            with self.subTest(function="test_page", alternative=alternative):
                dense = som.test_page(wide.to_numpy(), alternative=alternative)
                long = som.test_page(
                    omnibus_melted,
                    y_col="value",
                    group_col="group",
                    block_col="block",
                    block_id_col="block_id",
                    alternative=alternative,
                    melted=True,
                )
                np.testing.assert_allclose(dense, long, rtol=1e-13)

    def test_posthoc_miller_friedman(self):
        results = sp.posthoc_miller_friedman(self.df_bn)

        p_results = np.array(
            [
                [
                    1.0,
                    1.0,
                    0.9411963,
                    0.9724396000000001,
                    0.9724396000000001,
                    0.4717981,
                    0.9993864,
                ],
                [
                    1.0,
                    1.0,
                    0.9588993,
                    0.9823818000000001,
                    0.9823818000000001,
                    0.5256257,
                    0.9997869,
                ],
                [
                    0.9411963,
                    0.9588993,
                    1.0,
                    0.9999991,
                    0.9999991,
                    0.9823818000000001,
                    0.9968575999999999,
                ],
                [
                    0.9724396000000001,
                    0.9823818000000001,
                    0.9999991,
                    1.0,
                    1.0,
                    0.9588993,
                    0.9993864,
                ],
                [
                    0.9724396000000001,
                    0.9823818000000001,
                    0.9999991,
                    1.0,
                    1.0,
                    0.9588993,
                    0.9993864,
                ],
                [
                    0.4717981,
                    0.5256257,
                    0.9823818000000001,
                    0.9588993,
                    0.9588993,
                    1.0,
                    0.7803545999999999,
                ],
                [
                    0.9993864,
                    0.9997869,
                    0.9968575999999999,
                    0.9993864,
                    0.9993864,
                    0.7803545999999999,
                    1.0,
                ],
            ]
        )

        self.assertTrue(np.allclose(results, p_results))

    def test_posthoc_siegel_friedman(self):
        results = sp.posthoc_siegel_friedman(self.df_bn, p_adjust="bonferroni")

        p_results = (
            np.array(
                [
                    [
                        1.000000,
                        0.92471904,
                        0.18587673,
                        0.25683926,
                        0.25683926,
                        0.01816302,
                        0.57075039,
                    ],
                    [
                        0.92471904,
                        1.0000000,
                        0.2193026,
                        0.2986177,
                        0.2986177,
                        0.0233422,
                        0.6366016,
                    ],
                    [
                        0.18587673,
                        0.2193026,
                        1.0000000,
                        0.8501067,
                        0.8501067,
                        0.2986177,
                        0.4496918,
                    ],
                    [
                        0.25683926,
                        0.2986177,
                        0.8501067,
                        1.000000,
                        1.0000000,
                        0.2193026,
                        0.5707504,
                    ],
                    [
                        0.25683926,
                        0.2986177,
                        0.8501067,
                        1.0000000,
                        1.0000000,
                        0.2193026,
                        0.5707504,
                    ],
                    [
                        0.01816302,
                        0.0233422,
                        0.2986177,
                        0.2193026,
                        0.2193026,
                        1.000000,
                        0.07260094,
                    ],
                    [
                        0.57075039,
                        0.6366016,
                        0.4496918,
                        0.5707504,
                        0.5707504,
                        0.07260094,
                        1.000000,
                    ],
                ]
            )
            * 21
        )
        p_results[p_results > 1] = 1.0

        self.assertTrue(np.allclose(results, p_results))

    def test_posthoc_durbin(self):
        results = sp.posthoc_durbin(self.df_bn, p_adjust="holm")

        p_results = np.array(
            [
                [1.000000, 1.000000, 1.0, 1.0, 1.0, 0.381364, 1.0],
                [1.000000, 1.000000, 1.0, 1.0, 1.0, 0.444549, 1.0],
                [1.000000, 1.000000, 1.0, 1.0, 1.0, 1.000000, 1.0],
                [1.000000, 1.000000, 1.0, 1.0, 1.0, 1.000000, 1.0],
                [1.000000, 1.000000, 1.0, 1.0, 1.0, 1.000000, 1.0],
                [0.381364, 0.444549, 1.0, 1.0, 1.0, 1.000000, 1.0],
                [1.000000, 1.000000, 1.0, 1.0, 1.0, 1.000000, 1.0],
            ]
        )
        self.assertTrue(np.allclose(results, p_results))

    def test_posthoc_quade(self):
        results = sp.posthoc_quade(self.df_bn, p_adjust="bonferroni")

        p_results = (
            np.array(
                [
                    [
                        1.00000000,
                        0.67651326,
                        0.15432143,
                        0.17954686,
                        0.2081421,
                        0.02267043,
                        0.2081421,
                    ],
                    [
                        0.67651326,
                        1.00000000,
                        0.29595042,
                        0.33809987,
                        0.38443835,
                        0.0494024,
                        0.38443835,
                    ],
                    [
                        0.15432143,
                        0.29595042,
                        1.00000000,
                        0.92586499,
                        0.85245022,
                        0.29595042,
                        0.85245022,
                    ],
                    [
                        0.17954686,
                        0.33809987,
                        0.92586499,
                        1.00000000,
                        0.92586499,
                        0.25789648,
                        0.92586499,
                    ],
                    [
                        0.2081421,
                        0.38443835,
                        0.85245022,
                        0.92586499,
                        1.00000000,
                        0.22378308,
                        1.00000000,
                    ],
                    [
                        0.02267043,
                        0.0494024,
                        0.29595042,
                        0.25789648,
                        0.22378308,
                        1.00000000,
                        0.22378308,
                    ],
                    [
                        0.2081421,
                        0.38443835,
                        0.85245022,
                        0.92586499,
                        1.00000000,
                        0.22378308,
                        1.00000000,
                    ],
                ]
            )
            * 21
        )
        p_results[p_results > 1.0] = 1.0
        self.assertTrue(np.allclose(results, p_results))

    def test_posthoc_quade_norm(self):
        # With b blocks, k groups, scores s_ij = Q_i (r_ij - (k + 1) / 2), column sums S_j and
        # A = sum of all s_ij ** 2, Var(S_i - S_j) = 2 A / (k - 1) under H0. The reference
        # values are 2 (1 - Phi(|S_i - S_j| / sqrt(2 A / (k - 1)))), evaluated with NumPy.
        results = sp.posthoc_quade(self.df_bn, dist="normal")

        p_results = np.array(
            [
                [1.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                [0.6881085731, 1.0, np.nan, np.nan, np.nan, np.nan, np.nan],
                [0.1534984884, 0.3049579176, 1.0, np.nan, np.nan, np.nan, np.nan],
                [0.1808712315, 0.3489364996, 0.9289188686, 1.0, np.nan, np.nan, np.nan],
                [0.2117118319, 0.3967449176, 0.8584007530, 0.9289188686, 1.0, np.nan, np.nan],
                [0.0141614516, 0.0401970214, 0.3049579176, 0.2648228095, 0.2284853954, 1.0, np.nan],
                [0.2117118319, 0.3967449176, 0.8584007530, 0.9289188686, 1.0, 0.2284853954, 1.0],
            ]
        )
        tri_upper = np.triu_indices(p_results.shape[0], 1)
        p_results[tri_upper] = np.transpose(p_results)[tri_upper]
        np.testing.assert_allclose(results, p_results, rtol=0, atol=1e-9)

    def test_posthoc_quade_norm_two_groups_is_wilcoxon(self):
        # Quade's test with two groups is the Wilcoxon signed-rank test. The rounded data
        # contain ties and zero differences.
        import scipy.stats as ss

        rng = np.random.default_rng(0)
        for decimals in (8, 0):
            with self.subTest(decimals=decimals):
                x = np.round(rng.normal(size=(20, 2)) * 2, decimals)
                expected = ss.wilcoxon(
                    x[:, 0], x[:, 1], zero_method="pratt", correction=False, method="approx"
                ).pvalue
                result = sp.posthoc_quade(x, dist="normal").iloc[0, 1]
                np.testing.assert_allclose(result, expected, rtol=1e-12)

    def test_posthoc_quade_norm_constant_blocks(self):
        np.testing.assert_array_equal(sp.posthoc_quade(np.ones((5, 3)), dist="normal"), 1.0)

    def test_posthoc_quade_norm_type_i_error(self):
        # Under H0 the rejection rate of a pair at the 0.05 level must be close to 0.05 for
        # every number of groups.
        rng = np.random.default_rng(20240601)
        for k in (2, 3, 6):
            with self.subTest(k=k):
                tri_upper = np.triu_indices(k, 1)
                p = [
                    sp.posthoc_quade(rng.normal(size=(20, k)), dist="normal").to_numpy()[tri_upper]
                    for _ in range(1000)
                ]
                self.assertTrue(0.035 < np.mean(np.array(p) < 0.05) < 0.065)

    def test_posthoc_npm_test(self):
        # Only one of the six equally likely allocations places both largest
        # observations in the second group, so four of the 24 draws qualify.
        draws = iter(permutations([1, 2, 3, 4]))
        with patch.object(np.random, "permutation", lambda _: np.array(next(draws))):
            results = sp.posthoc_npm_test([[1, 2], [3, 4]], nperm=24)
        np.testing.assert_array_equal(results, [[1, 5 / 25], [5 / 25, 1]])

    def test_posthoc_vanwaerden(self):
        r_results = np.array(
            [
                [1, 1.054709e-02, 6.476665e-11],
                [1.054709e-02, 1, 4.433141e-06],
                [6.476665e-11, 4.433141e-06, 1],
            ]
        )

        results = sp.posthoc_vanwaerden(self.df, val_col="pulse", group_col="kind", p_adjust="holm")
        self.assertTrue(np.allclose(results, r_results))

    def test_posthoc_dscf(self):
        r_results = np.array(
            [
                [1, 4.430682e-02, 9.828003e-08],
                [4.430682e-02, 1, 5.655274e-05],
                [9.828003e-08, 5.655274e-05, 1],
            ]
        )

        results = sp.posthoc_dscf(self.df, val_col="pulse", group_col="kind")
        np.testing.assert_allclose(results, r_results, rtol=1e-5, atol=0)

    def test_posthoc_dscf_matches_pairwise_pandas_reference(self):
        import scipy.stats as ss

        data = DataFrame(
            {
                "group": ["z", "a", "m", "z", "a", "m", "z", "a", "m", "z", "m"],
                "value": [1.0, 1.0, 2.0, 2.0, 3.0, 2.0, np.nan, 3.0, 5.0, 6.0, 6.0],
            }
        )
        groups = data["group"].unique()
        expected = np.zeros((groups.size, groups.size))

        for i, j in zip(*np.triu_indices(groups.size, 1)):
            pair = data.loc[data["group"].isin([groups[i], groups[j]])].copy()
            pair["rank"] = pair["value"].rank()
            counts = pair.groupby("group", observed=True)["value"].count()
            rank_sums = pair.groupby("group", observed=True)["rank"].sum()
            ni, nj = counts.loc[groups[i]], counts.loc[groups[j]]
            ri, rj = rank_sums.loc[groups[i]], rank_sums.loc[groups[j]]
            u = np.array(
                [
                    ni * nj + nj * (nj + 1) / 2.0 - rj,
                    ni * nj + ni * (ni + 1) / 2.0 - ri,
                ]
            )
            size = ni + nj
            tie_counts = pair["rank"].value_counts().to_numpy()
            ties = np.sum((tie_counts**3 - tie_counts) / 12.0)
            variance = (ni * nj / (size * (size - 1.0))) * ((size**3 - size) / 12.0 - ties)
            statistic = np.sqrt(2.0) * (u.min() - ni * nj / 2.0) / np.sqrt(variance)
            expected[i, j] = ss.studentized_range.sf(abs(statistic), groups.size, np.inf)
            expected[j, i] = expected[i, j]

        np.fill_diagonal(expected, 1.0)
        result = sp.posthoc_dscf(data, val_col="value", group_col="group", sort=False)

        self.assertEqual(list(result.index), ["z", "a", "m"])
        np.testing.assert_allclose(result, expected, rtol=1e-13, equal_nan=True)

    def test_posthoc_ttest(self):
        r_results = np.array(
            [
                [1, 9.757069e-03, 4.100954e-07],
                [9.757069e-03, 1, 1.556010e-05],
                [4.100954e-07, 1.556010e-05, 1],
            ]
        )

        results = sp.posthoc_ttest(
            self.df, val_col="pulse", group_col="kind", equal_var=False, p_adjust="holm"
        )
        self.assertTrue(np.allclose(results, r_results))

    def test_posthoc_ttest_pooled(self):
        x = [[1, 2, 3, 5, 1], [12, 31, 54, 50, 40], [10, 12, 6, 74, 11]]
        r_results = np.array(
            [
                [1, 0.04226866, 0.24706893],
                [0.04226866, 1, 0.2482456],
                [0.24706893, 0.2482456, 1],
            ]
        )

        results = sp.posthoc_ttest(x, equal_var=False, p_adjust="holm", pool_sd=True)
        self.assertTrue(np.allclose(results, r_results))

    def test_posthoc_tukey_hsd(self):
        x = [[1, 2, 3, 4, 5], [35, 31, 75, 40, 21], [10, 6, 9, 6, 1]]
        results = sp.posthoc_tukey_hsd(x)
        n_results = np.array(
            [
                [1.0, 0.000991287, 0.897449027],
                [0.000991287, 1.0, 0.00210909],
                [0.897449027, 0.00210909, 1.0],
            ]
        )
        self.assertTrue(np.allclose(n_results, results))

    def test_posthoc_tukey_hsd_repeated_index(self):
        from scipy.stats import tukey_hsd

        samples = [[1, 2, 3], [5, 7, 9, 11], [10, 12, 15, 18, 20]]
        groups = ["third", "first", "second"]
        frame = pd.concat(
            [DataFrame({"value": values, "group": group}) for values, group in zip(samples, groups)]
        )
        expected = DataFrame(tukey_hsd(*samples).pvalue, index=groups, columns=groups)
        indices = [frame.index, frame.index.map(str), ["observation"] * len(frame)]

        for index in indices:
            for sort in (False, True):
                with self.subTest(index=list(index), sort=sort):
                    data = frame.set_axis(index)
                    original = data.copy(deep=True)
                    result = sp.posthoc_tukey_hsd(
                        data, val_col="value", group_col="group", sort=sort
                    )
                    np.testing.assert_allclose(
                        result, expected.loc[result.index, result.columns], atol=1e-14
                    )
                    pd.testing.assert_frame_equal(data, original)

    def test_posthoc_mannwhitney(self):
        r_results = (
            np.array(
                [
                    [1, 3.420508e-08, 1.714393e-02],
                    [3.420508e-08, 1, 1.968352e-05],
                    [1.714393e-02, 1.968352e-05, 1],
                ]
            )
            * 3
        )
        np.fill_diagonal(r_results, 1)

        results = sp.posthoc_mannwhitney(
            self.df, val_col="pulse", group_col="kind", p_adjust="bonferroni"
        ).values
        self.assertTrue(np.allclose(results, r_results))

    def test_posthoc_mannwhitney_ndarray(self):
        _x = [[1, 2, 3, 5, 1], [12, 31, 54, 50, 40], [10, 12, 6, 74, 11]]
        x = np.array(_x)
        g = np.repeat([0, 1, 2], 5)
        nd = np.column_stack((x.ravel(), g))
        xdf = DataFrame(dict(zip(list("abc"), _x))).melt(var_name="groups", value_name="vals")
        results = sp.posthoc_mannwhitney(xdf, val_col="vals", group_col="groups").values
        nd_results = sp.posthoc_mannwhitney(nd, val_col=0, group_col=1).values
        self.assertTrue(np.allclose(nd_results, results))

    def _mannwhitney_reference(self, samples, alternative, use_continuity=True):
        from scipy.stats import mannwhitneyu

        k = len(samples)
        ref = np.ones((k, k))
        for i in range(k):
            for j in range(k):
                if i != j:
                    ref[i, j] = mannwhitneyu(
                        samples[i],
                        samples[j],
                        alternative=alternative,
                        use_continuity=use_continuity,
                    )[1]
        return ref

    def test_posthoc_mannwhitney_one_sided(self):
        samples = [[1, 2, 3, 4, 5], [3, 4, 5, 6, 7, 8], [2, 9, 10, 11, 12, 13, 14]]
        x = np.concatenate(samples)
        g = np.repeat([0, 1, 2], [len(s) for s in samples])
        df = DataFrame({"vals": x, "groups": g})
        for alternative in ("less", "greater", "Less"):
            for use_continuity in (True, False):
                with self.subTest(alternative=alternative, use_continuity=use_continuity):
                    results = sp.posthoc_mannwhitney(
                        df,
                        val_col="vals",
                        group_col="groups",
                        alternative=alternative,
                        use_continuity=use_continuity,
                    )
                    ref = self._mannwhitney_reference(samples, alternative.lower(), use_continuity)
                    np.testing.assert_allclose(results.to_numpy(), ref, rtol=1e-12)
                    self.assertFalse(np.allclose(results.to_numpy(), results.to_numpy().T))

    def test_posthoc_mannwhitney_one_sided_p_adjust(self):
        # The cells above and below the diagonal are adjusted as two families.
        samples = [[1, 2, 3, 4, 5], [3, 4, 5, 6, 7, 8], [2, 9, 10, 11, 12, 13, 14]]
        df = DataFrame(
            {
                "vals": np.concatenate(samples),
                "groups": np.repeat([0, 1, 2], [len(s) for s in samples]),
            }
        )
        ref = self._mannwhitney_reference(samples, "less")
        results = sp.posthoc_mannwhitney(
            df, val_col="vals", group_col="groups", alternative="less", p_adjust="bonferroni"
        ).to_numpy()
        expected = np.ones((3, 3))
        for idx in (np.triu_indices(3, 1), np.tril_indices(3, -1)):
            expected[idx] = np.minimum(ref[idx] * 3, 1.0)
        np.testing.assert_allclose(results, expected, rtol=1e-12)

    def test_posthoc_mannwhitney_two_sided_symmetric(self):
        samples = [[1, 2, 3, 4, 5], [3, 4, 5, 6, 7, 8], [2, 9, 10, 11, 12, 13, 14]]
        df = DataFrame(
            {
                "vals": np.concatenate(samples),
                "groups": np.repeat([0, 1, 2], [len(s) for s in samples]),
            }
        )
        results = sp.posthoc_mannwhitney(df, val_col="vals", group_col="groups").to_numpy()
        ref = self._mannwhitney_reference(samples, "two-sided")
        np.testing.assert_allclose(results, ref, rtol=1e-12)
        np.testing.assert_array_equal(results, results.T)

    def test_posthoc_mannwhitney_alternative_case(self):
        # The comparison with "two-sided" ignores case, so the two-sided path
        # makes one SciPy call per pair.
        samples = [[1, 2, 3, 4, 5], [3, 4, 5, 6, 7, 8], [2, 9, 10, 11, 12, 13, 14]]
        with patch.object(sp.ss, "mannwhitneyu", wraps=sp.ss.mannwhitneyu) as m:
            results = sp.posthoc_mannwhitney(samples, alternative="Two-Sided", sort=False)
        self.assertEqual(m.call_count, 3)
        np.testing.assert_array_equal(results.to_numpy(), results.to_numpy().T)

    def test_posthoc_wilcoxon(self):
        r_results = (
            np.array(
                [
                    [1, 2.337133e-03, 2.857818e-06],
                    [2.337133e-03, 1, 1.230888e-05],
                    [2.857818e-06, 1.230888e-05, 1],
                ]
            )
            * 3
        )
        np.fill_diagonal(r_results, 1)

        results = sp.posthoc_wilcoxon(
            self.df.sort_index(),
            val_col="pulse",
            group_col="kind",
            method="approx",
            p_adjust="bonferroni",
        )
        np.testing.assert_allclose(results, r_results, rtol=1e-5, atol=0)

    def test_posthoc_scheffe(self):
        r_results = np.array(
            [
                [1.0, 3.378449e-01, 3.047472e-10],
                [3.378449e-01, 1.0, 2.173209e-07],
                [3.047472e-10, 2.173209e-07, 1.0],
            ]
        )

        results = sp.posthoc_scheffe(self.df.sort_index(), val_col="pulse", group_col="kind")
        self.assertTrue(np.allclose(results, r_results))

    def test_posthoc_tamhane(self):
        r_results = np.array(
            [
                [1, 2.898653e-02, 4.100954e-07],
                [2.898653e-02, 1, 2.333996e-05],
                [4.100954e-07, 2.333996e-05, 1],
            ]
        )

        results = sp.posthoc_tamhane(self.df.sort_index(), val_col="pulse", group_col="kind")
        self.assertTrue(np.allclose(results, r_results))

    def test_posthoc_tamhane_nw(self):
        r_results = np.array(
            [
                [1, 2.883219e-02, 4.780682e-08],
                [2.883219e-02, 1, 8.643683e-06],
                [4.780682e-08, 8.643683e-06, 1],
            ]
        )

        results = sp.posthoc_tamhane(
            self.df.sort_index(), val_col="pulse", group_col="kind", welch=False
        )
        self.assertTrue(np.allclose(results, r_results))

    def test_posthoc_tamhane_four_groups(self):
        # With k = 3 groups, k equals the number of comparisons k(k-1)/2, so the
        # tests above can't tell them apart. PMCMRplus::tamhaneT2Test reference.
        x = [[1, 2, 3, 5, 1], [12, 31, 54, 62, 12], [10, 12, 6, 74, 11], [4, 8, 6, 9, 7]]
        r_results = np.array(
            [
                [1, 0.204744793, 0.722331360, 0.029586436],
                [0.204744793, 1, 0.985168920, 0.299325097],
                [0.722331360, 0.985168920, 1, 0.869613235],
                [0.029586436, 0.299325097, 0.869613235, 1],
            ]
        )
        results = sp.posthoc_tamhane(x)
        self.assertTrue(np.allclose(results, r_results))

        r_results = np.array(
            [
                [1, 0.091051495, 0.639431378, 0.028546564],
                [0.091051495, 1, 0.985012591, 0.168647300],
                [0.639431378, 0.985012591, 1, 0.830571846],
                [0.028546564, 0.168647300, 0.830571846, 1],
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            results = sp.posthoc_tamhane(x, welch=False)
        self.assertTrue(np.allclose(results, r_results))

    def test_posthoc_tukey(self):
        r_results = np.array(
            [
                [1, 3.042955e-01, 4.308631e-10],
                [3.042955e-01, 1, 9.946571e-08],
                [4.308631e-10, 9.946571e-08, 1],
            ]
        )

        results = sp.posthoc_tukey(self.df.sort_index(), val_col="pulse", group_col="kind")
        self.assertTrue(np.allclose(results, r_results, atol=1.0e-3))

    def test_posthoc_dunnett(self):
        from scipy import stats

        r_results = [8.125844e-11, 2.427434e-01]
        original = stats.dunnett
        seed_key = "rng" if "rng" in inspect.signature(original).parameters else "random_state"

        def seeded_dunnett(*args, **kwargs):
            return original(*args, **{**kwargs, seed_key: np.random.default_rng(731)})

        with patch.object(stats, "dunnett", seeded_dunnett):
            kwargs = {"val_col": "pulse", "group_col": "kind", "control": "rest"}
            series = sp.posthoc_dunnett(self.df.sort_index(), to_matrix=False, **kwargs)
            matrix = sp.posthoc_dunnett(self.df.sort_index(), to_matrix=True, **kwargs)
        self.assertEqual(series.index.tolist(), [("rest", "running"), ("rest", "walking")])
        # QMC integration cannot resolve this tiny tail to relative precision.
        self.assertAlmostEqual(series.iloc[0], r_results[0], delta=1e-8)
        self.assertAlmostEqual(series.iloc[1], r_results[1], delta=1e-4)
        np.testing.assert_array_equal(
            [matrix.loc["rest", "running"], matrix.loc["rest", "walking"]], series
        )

    # Sachs-style 3-group example; reference p-values below come from PMCMRplus R.
    new_x = [[1, 2, 3, 5, 1], [12, 31, 54, 62, 12], [10, 12, 6, 74, 11]]
    # 6-block x 3-group design for the block-design tests below.
    new_block = np.array(
        [[31, 27, 24], [31, 28, 31], [45, 29, 46], [21, 18, 48], [42, 36, 46], [32, 17, 40]]
    )

    def test_posthoc_games_howell(self):
        # PMCMRplus::gamesHowellTest reference.
        r_results = np.array(
            [
                [1.0, 0.0785989, 0.3573167],
                [0.0785989, 1.0, 0.7701901],
                [0.3573167, 0.7701901, 1.0],
            ]
        )
        results = sp.posthoc_games_howell(self.new_x)
        self.assertTrue(np.allclose(results, r_results, atol=1e-6))

    def test_posthoc_dunnett_t3(self):
        # PMCMRplus::dunnettT3Test reference. R computes the multivariate t
        # probabilities with pmvt, which is randomized and accurate to ~1e-4.
        r_results = np.array(
            [
                [1.0, 0.09297235, 0.41880331],
                [0.09297235, 1.0, 0.86064362],
                [0.41880331, 0.86064362, 1.0],
            ]
        )
        results = sp.posthoc_dunnett_t3(self.new_x)
        self.assertTrue(np.allclose(results, r_results, atol=5e-4))

    def test_smm_sf_single_variate(self):
        from scipy.stats import t as student_t

        for df in (1, 2, 5, 30, 1000):
            for t in (0, 1, 10, 100, 1000):
                with self.subTest(df=df, t=t):
                    expected = 2.0 * student_t.sf(t, df)
                    actual = getattr(sp, "__smm_sf")(t, df, 1)
                    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)

    def test_posthoc_dunnett_t3_large_statistic(self):
        x = [[0, 0.02], [1000, 1002], [2000, 2002]]
        results = sp.posthoc_dunnett_t3(x)
        self.assertAlmostEqual(results.iloc[0, 1], 0.00105730918387, places=12)

    def test_posthoc_dunnett_t3_equal_means(self):
        with np.errstate(divide="raise", invalid="raise"):
            results = sp.posthoc_dunnett_t3([[0, 2], [0, 2]])
        np.testing.assert_array_equal(results, np.ones((2, 2)))

    def test_posthoc_lsd(self):
        # PMCMRplus::lsdTest reference.
        r_results = np.array(
            [
                [1.0, 0.03673861, 0.16138011],
                [0.03673861, 1.0, 0.4081858],
                [0.16138011, 0.4081858, 1.0],
            ]
        )
        results = sp.posthoc_lsd(self.new_x)
        self.assertTrue(np.allclose(results, r_results, atol=1e-6))

    def test_posthoc_snk(self):
        # PMCMRplus::snkTest reference.
        r_results = np.array(
            [
                [1.0, 0.08675522, 0.16138011],
                [0.08675522, 1.0, 0.4081858],
                [0.16138011, 0.4081858, 1.0],
            ]
        )
        results = sp.posthoc_snk(self.new_x)
        self.assertTrue(np.allclose(results, r_results, atol=1e-6))

    def test_posthoc_duncan(self):
        # PMCMRplus::duncanTest reference.
        r_results = np.array(
            [
                [1.0, 0.04436159, 0.16138011],
                [0.04436159, 1.0, 0.4081858],
                [0.16138011, 0.4081858, 1.0],
            ]
        )
        results = sp.posthoc_duncan(self.new_x)
        self.assertTrue(np.allclose(results, r_results, atol=1e-6))

    def test_posthoc_median(self):
        # PMCMRplus::medianAllPairsTest(p.adjust.method="none") reference.
        r_results = np.array(
            [
                [1.0, 0.001565402, 0.113846298],
                [0.001565402, 1.0, 0.03843393],
                [0.113846298, 0.03843393, 1.0],
            ]
        )
        results = sp.posthoc_median(self.new_x)
        self.assertTrue(np.allclose(results, r_results, atol=1e-6))

        # only off-diagonal entries should be adjusted
        adjusted = sp.posthoc_median(self.new_x, p_adjust="holm")
        self.assertTrue(np.allclose(np.diag(adjusted), 1.0))
        triangle = np.triu_indices(3, 1)
        expected_adjusted = reference_adjustment(r_results[triangle], "holm")
        np.testing.assert_allclose(
            adjusted.to_numpy()[triangle], expected_adjusted, rtol=1e-6, atol=0
        )

    def test_posthoc_steel(self):
        from scipy.stats import mannwhitneyu

        results = sp.posthoc_steel(self.new_x, control=1, to_matrix=False)
        # equivalent to pairwise Mann-Whitney U vs. control
        expected = [
            mannwhitneyu(self.new_x[1], self.new_x[0], alternative="two-sided").pvalue,
            mannwhitneyu(self.new_x[2], self.new_x[0], alternative="two-sided").pvalue,
        ]
        self.assertTrue(np.allclose(results.to_numpy(), expected))

        results_mt = sp.posthoc_steel(self.new_x, control=1, to_matrix=True)
        self.assertAlmostEqual(results_mt.loc[1, 2], expected[0])
        self.assertAlmostEqual(results_mt.loc[1, 3], expected[1])
        self.assertTrue(np.all(np.diag(results_mt) == 1.0))

    def test_posthoc_demsar(self):
        # PMCMRplus::frdManyOneDemsarTest reference.
        results = sp.posthoc_demsar(self.new_block, control=0, to_matrix=False)
        self.assertTrue(np.allclose(results.to_numpy(), [0.06060197, 0.56370286], atol=1e-6))

    def test_jonckheere(self):
        x = [1, 2, 3, 5, 1, 12, 31, 54, 62, 12, 10, 12, 6, 74, 11]
        g = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]
        # PMCMRplus::jonckheereTest reference.
        with self.assertWarns(UserWarning):
            p, stat = som.test_jonckheere(DataFrame({"x": x, "g": g}), val_col="x", group_col="g")
        self.assertAlmostEqual(stat, 1.964161, places=5)
        self.assertAlmostEqual(p, 0.04951137, places=5)

    def test_jonckheere_pair_counts_with_ties(self):
        groups = [np.array([1, 2, 2, 5]), np.array([2, 3, 5]), np.array([1, 5, 6, 6])]
        expected_j = sum(
            np.sum(xj[:, None] > xi[None, :]) + 0.5 * np.sum(xj[:, None] == xi[None, :])
            for i, xi in enumerate(groups[:-1])
            for xj in groups[i + 1 :]
        )
        sizes = np.array([group.size for group in groups], dtype=float)
        expected_s = expected_j - (sizes.sum() ** 2 - np.sum(sizes**2)) / 4.0

        with self.assertWarns(UserWarning):
            _, stat = som.test_jonckheere(groups)

        values = np.concatenate(groups)
        tie_sizes = np.unique(values, return_counts=True)[1].astype(float)
        n = sizes.sum()
        scale = np.sqrt(
            (
                n * (n - 1.0) * (2.0 * n + 5.0)
                - np.sum(sizes * (sizes - 1.0) * (2.0 * sizes + 5.0))
                - np.sum(tie_sizes * (tie_sizes - 1.0) * (2.0 * tie_sizes + 5.0))
            )
            / 72.0
            + (
                np.sum(sizes * (sizes - 1.0) * (sizes - 2.0))
                * np.sum(tie_sizes * (tie_sizes - 1.0) * (tie_sizes - 2.0))
            )
            / (36.0 * n * (n - 1.0) * (n - 2.0))
            + (np.sum(sizes * (sizes - 1.0)) * np.sum(tie_sizes * (tie_sizes - 1.0)))
            / (8.0 * n * (n - 1.0))
        )
        self.assertAlmostEqual(stat, expected_s / scale)

    def test_page(self):
        # PMCMRplus::pageTest reference.
        p, stat = som.test_page(self.new_block, alternative="greater")
        self.assertAlmostEqual(stat, 0.43301270, places=6)
        self.assertAlmostEqual(p, 0.33250277, places=6)

    def test_hartley(self):
        p, stat, df = som.test_hartley(self.new_x, n_perm=20000)
        # stat is deterministic; only the MC p-value varies
        self.assertAlmostEqual(stat, 296.71428571428567, places=5)
        self.assertEqual(df, 4)
        self.assertTrue(0.0 <= p <= 0.05)

    def test_hartley_chunking_preserves_seeded_reference(self):
        import scipy.stats as ss

        data = [[1, 2, 3, 4, 5], [2, 3, 5, 7, 11], [4, 5, 6, 7, 8]]
        variances = np.array([np.var(group, ddof=1) for group in data])
        statistic = variances.max() / variances.min()
        n_perm = 25001

        np.random.seed(2468)
        simulated = ss.chi2.rvs(4, size=(n_perm, len(data)))
        expected = np.mean(simulated.max(axis=1) / simulated.min(axis=1) >= statistic)
        expected_next = np.random.random(8)

        np.random.seed(2468)
        actual, actual_statistic, actual_df = som.test_hartley(data, n_perm=n_perm)
        actual_next = np.random.random(8)

        self.assertEqual(actual, expected)
        self.assertEqual(actual_statistic, statistic)
        self.assertEqual(actual_df, 4)
        np.testing.assert_array_equal(actual_next, expected_next)

    def test_test_median(self):
        # PMCMRplus::medianTest reference.
        p, stat, dof = som.test_median(self.new_x)
        self.assertAlmostEqual(stat, 10.178571, places=5)
        self.assertAlmostEqual(p, 0.006162420, places=6)
        self.assertEqual(dof, 2)


class TestCompactLetterDisplay(unittest.TestCase):
    # Piepho (2004) Example 1:
    # Groups 0-3, significant pairs: (0,1), (0,2), (0,3), (1,3)
    # Expected: ['a  ', ' b ', ' bc', '  c']
    piepho1_pv = np.array(
        [
            [-1.0, 0.01, 0.01, 0.01],
            [0.01, -1.0, 0.50, 0.01],
            [0.01, 0.50, -1.0, 0.50],
            [0.01, 0.01, 0.50, -1.0],
        ]
    )

    def test_piepho_example1_letters(self):
        result = spg2.compact_letter_display(self.piepho1_pv)
        self.assertEqual(list(result), ["a  ", " b ", " bc", "  c"])

    def test_piepho_example1_index(self):
        result = spg2.compact_letter_display(self.piepho1_pv)
        self.assertEqual(list(result.index), [0, 1, 2, 3])

    def test_dataframe_input_preserves_names(self):
        df = DataFrame(self.piepho1_pv, index=["A", "B", "C", "D"], columns=["A", "B", "C", "D"])
        result = spg2.compact_letter_display(df)
        self.assertEqual(list(result.index), ["A", "B", "C", "D"])
        self.assertEqual(list(result), ["a  ", " b ", " bc", "  c"])

    def test_custom_names(self):
        result = spg2.compact_letter_display(self.piepho1_pv, names=["w", "x", "y", "z"])
        self.assertEqual(list(result.index), ["w", "x", "y", "z"])

    def test_all_different(self):
        # all pairs differ -> unique letter each
        pv = np.array(
            [
                [-1.0, 0.01, 0.01],
                [0.01, -1.0, 0.01],
                [0.01, 0.01, -1.0],
            ]
        )
        result = spg2.compact_letter_display(pv)
        letters = [s.strip() for s in result]
        self.assertEqual(len(set(letters)), 3)
        self.assertTrue(all(len(s.strip()) == 1 for s in result))

    def test_none_different(self):
        # no pairs differ -> shared letter
        pv = np.array(
            [
                [-1.0, 0.80, 0.90],
                [0.80, -1.0, 0.70],
                [0.90, 0.70, -1.0],
            ]
        )
        result = spg2.compact_letter_display(pv)
        self.assertEqual(len(set(result)), 1)
        self.assertEqual(result.iloc[0].strip(), "a")

    def test_series_name(self):
        result = spg2.compact_letter_display(self.piepho1_pv)
        self.assertEqual(result.name, "letters")


class TestBugRegressions(unittest.TestCase):
    """Regression tests guarding previously-fixed bugs and edge cases."""

    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())

    df_bn = np.array([[4, 3, 4, 4, 5, 6, 3], [1, 2, 3, 5, 6, 7, 7], [1, 2, 6, 4, 1, 5, 1]])

    # --- _global.global_f_test return type ---
    def test_global_f_test_returns_scalar_by_default(self):
        """global_f_test must return a float when stat=False (default)."""
        a = np.array([0.9, 0.1, 0.01, 0.99, 1.0, 0.02, 0.04])
        r = spg.global_f_test(a)
        self.assertIsInstance(r, float)
        self.assertAlmostEqual(r, 0.01294562)

    def test_global_f_test_returns_tuple_when_stat_true(self):
        a = np.array([0.9, 0.1, 0.01, 0.99, 1.0, 0.02, 0.04])
        out = spg.global_f_test(a, stat=True)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 2)

    # --- _outliers.outliers_iqr list input and boundary handling ---
    def test_outliers_iqr_accepts_list_input(self):
        """outliers_iqr(ret='filtered') must accept python lists."""
        x_list = [4, 5, 6, 10, 12, 4, 3, 1, 2, 3, 23, 5, 3]
        filtered = so.outliers_iqr(x_list, ret="filtered")
        np.testing.assert_array_equal(filtered, np.array([4, 5, 6, 10, 4, 3, 1, 2, 3, 5, 3]))

    def test_outliers_iqr_boundary_values_kept(self):
        """Boundary values must be kept as non-outliers, not dropped from both sets."""
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 11.5])
        # upper limit = 6.25 + 1.5*3.5 = 11.5
        filtered = so.outliers_iqr(x, ret="filtered")
        outliers = so.outliers_iqr(x, ret="outliers")
        self.assertIn(11.5, filtered.tolist())
        self.assertNotIn(11.5, outliers.tolist())
        self.assertEqual(len(filtered) + len(outliers), len(x))

    def test_outliers_iqr_indices_partition_is_complete(self):
        """Indices and outliers_indices together must form a complete partition."""
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 11.5, 100.0])
        ix = so.outliers_iqr(x, ret="indices")
        ox = so.outliers_iqr(x, ret="outliers_indices")
        self.assertEqual(sorted(ix.tolist() + ox.tolist()), list(range(len(x))))

    # --- _plotting.sign_plot numpy array g ---
    def test_sign_plot_accepts_numpy_array_g(self):
        """sign_plot must accept numpy arrays as the group label argument."""
        x = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1]])
        ax = splt.sign_plot(x, g=np.array(["a", "b", "c"]), flat=True, labels=False)
        self.assertTrue(isinstance(ax, ma._axes.Axes))

    # --- _posthocs.__convert_to_df val_id=0 / group_id=0 ---
    def test_convert_to_df_handles_zero_indices(self):
        """Column index 0 must not be treated as a missing argument by inference."""
        _x = [[1, 2, 3, 5, 1], [12, 31, 54, 50, 40], [10, 12, 6, 74, 11]]
        x = np.array(_x)
        g = np.repeat([0, 1, 2], 5)
        nd = np.column_stack((x.ravel(), g))
        results = sp.posthoc_mannwhitney(nd, val_col=0, group_col=1).values
        xdf = DataFrame(dict(zip(list("abc"), _x))).melt(var_name="groups", value_name="vals")
        ref = sp.posthoc_mannwhitney(xdf, val_col="vals", group_col="groups").values
        np.testing.assert_allclose(results, ref)

    # --- _posthocs.posthoc_dunnett full diagonal ---
    def test_posthoc_dunnett_diagonal_all_ones(self):
        """Full diagonal of the matrix form must be 1.0, including treatments."""
        np.random.seed(0)
        x = DataFrame(
            {
                "val": list(np.random.normal(0, 1, 10))
                + list(np.random.normal(1, 1, 10))
                + list(np.random.normal(0.5, 1, 10)),
                "grp": ["ctrl"] * 10 + ["a"] * 10 + ["b"] * 10,
            }
        )
        r = sp.posthoc_dunnett(x, val_col="val", group_col="grp", control="ctrl", to_matrix=True)
        self.assertEqual(r.loc["ctrl", "ctrl"], 1.0)
        self.assertEqual(r.loc["a", "a"], 1.0)
        self.assertEqual(r.loc["b", "b"], 1.0)

    # --- Universal invariants: symmetry, unit diagonal, p-value range ---
    def _assert_symmetric_with_unit_diagonal(self, mat, atol=1e-12):
        arr = np.asarray(mat)
        self.assertEqual(arr.shape[0], arr.shape[1])
        np.testing.assert_allclose(arr, arr.T, atol=atol)
        np.testing.assert_allclose(np.diag(arr), 1.0, atol=atol)

    def test_pairwise_matrices_symmetric_and_unit_diagonal(self):
        """Pairwise post-hoc tests must return a symmetric matrix with unit diagonal."""
        df = exercise()
        df[df.columns[df.dtypes == "category"]] = df[df.columns[df.dtypes == "category"]].astype(
            object
        )

        for fn in (
            sp.posthoc_conover,
            sp.posthoc_dunn,
            sp.posthoc_nemenyi,
            sp.posthoc_vanwaerden,
            sp.posthoc_dscf,
            sp.posthoc_ttest,
            sp.posthoc_tukey,
            sp.posthoc_tukey_hsd,
            sp.posthoc_mannwhitney,
            sp.posthoc_scheffe,
            sp.posthoc_tamhane,
        ):
            with self.subTest(func=fn.__name__):
                result = fn(df, val_col="pulse", group_col="kind")
                self._assert_symmetric_with_unit_diagonal(result)

    def test_block_pairwise_matrices_symmetric_and_unit_diagonal(self):
        """Same invariant for block-design pairwise tests."""
        for fn in (
            sp.posthoc_nemenyi_friedman,
            sp.posthoc_conover_friedman,
            sp.posthoc_siegel_friedman,
            sp.posthoc_miller_friedman,
            sp.posthoc_durbin,
            sp.posthoc_quade,
        ):
            with self.subTest(func=fn.__name__):
                result = fn(self.df_bn)
                self._assert_symmetric_with_unit_diagonal(result)

    def test_pairwise_matrices_pvalues_in_range(self):
        """p-values must always lie in [0, 1]."""
        df = exercise()
        df[df.columns[df.dtypes == "category"]] = df[df.columns[df.dtypes == "category"]].astype(
            object
        )
        for fn in (
            sp.posthoc_conover,
            sp.posthoc_dunn,
            sp.posthoc_nemenyi,
            sp.posthoc_vanwaerden,
            sp.posthoc_dscf,
            sp.posthoc_ttest,
            sp.posthoc_tukey,
            sp.posthoc_tukey_hsd,
            sp.posthoc_mannwhitney,
            sp.posthoc_scheffe,
            sp.posthoc_tamhane,
        ):
            with self.subTest(func=fn.__name__):
                arr = np.asarray(fn(df, val_col="pulse", group_col="kind"))
                self.assertTrue(np.all(arr >= 0))
                self.assertTrue(np.all(arr <= 1.0 + 1e-12))

    # --- posthoc_ttest correctness vs scipy ---
    def test_posthoc_ttest_matches_scipy_independent(self):
        """Non-pooled posthoc_ttest must match scipy.ttest_ind exactly per pair."""
        import scipy.stats as ss

        np.random.seed(123)
        groups = {
            "g1": np.random.normal(0, 1.0, 30),
            "g2": np.random.normal(0.5, 1.0, 30),
            "g3": np.random.normal(0.2, 1.0, 30),
        }
        x = DataFrame(
            {
                "val": np.concatenate(list(groups.values())),
                "grp": np.repeat(list(groups.keys()), 30),
            }
        )
        result = sp.posthoc_ttest(x, val_col="val", group_col="grp", pool_sd=False, equal_var=True)
        ref_12 = ss.ttest_ind(groups["g1"], groups["g2"], equal_var=True)[1]
        ref_13 = ss.ttest_ind(groups["g1"], groups["g3"], equal_var=True)[1]
        ref_23 = ss.ttest_ind(groups["g2"], groups["g3"], equal_var=True)[1]
        self.assertAlmostEqual(result.loc["g1", "g2"], ref_12, places=10)
        self.assertAlmostEqual(result.loc["g1", "g3"], ref_13, places=10)
        self.assertAlmostEqual(result.loc["g2", "g3"], ref_23, places=10)

    # --- outliers_gesd null behavior ---
    def test_outliers_gesd_no_outliers_returns_data_unchanged(self):
        """GESD must return the sorted input unchanged when no outliers are detected."""
        np.random.seed(7)
        data = np.random.normal(0, 1, 60)
        filtered = so.outliers_gesd(data, 5, hypo=False)
        mask = so.outliers_gesd(data, 5, hypo=True)
        np.testing.assert_array_equal(filtered, np.sort(data))
        self.assertEqual(mask.dtype, bool)
        self.assertFalse(mask.any())

    # --- sign_array values ---
    def test_sign_array_returns_only_known_values(self):
        """sign_array values must be among {-1, 0, 1}."""
        rng = np.random.RandomState(0)
        pv = rng.uniform(0, 1, size=(5, 5))
        pv = (pv + pv.T) / 2.0
        np.fill_diagonal(pv, 1.0)
        sa = splt.sign_array(pv, alpha=0.1)
        unique_vals = set(np.unique(sa).tolist())
        self.assertTrue(unique_vals.issubset({-1.0, 0.0, 1.0}))

    def test_global_simes_handles_tied_pvalues(self):
        self.assertAlmostEqual(spg.global_simes_test([0.01, 0.01]), 0.01)
        self.assertEqual(spg.global_simes_test([1.0, 1.0, 1.0]), 1.0)

    def test_global_tests_reject_invalid_pvalues_with_guidance(self):
        invalid_inputs = ([], [np.nan], [-0.1, 0.5], [0.5, 1.1])
        for function in (spg.global_simes_test, spg.global_f_test):
            for values in invalid_inputs:
                with self.subTest(function=function.__name__, values=values):
                    with self.assertRaisesRegex(ValueError, "finite p-values between 0 and 1"):
                        function(values)

    def test_wide_two_group_ndarray_matches_list_input(self):
        groups = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        expected = sp.posthoc_dunn(groups)
        actual = sp.posthoc_dunn(np.asarray(groups))
        np.testing.assert_allclose(actual, expected)

    def test_posthoc_ttest_rejects_nonfinite_observations_with_guidance(self):
        with self.assertRaisesRegex(ValueError, "remove or impute missing values"):
            sp.posthoc_ttest([[1.0, 2.0, np.nan], [3.0, 4.0, 5.0]])

    def test_outliers_gesd_tracks_duplicate_observations_independently(self):
        data = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 100.0, 100.0])
        mask = so.outliers_gesd(data, outliers=2, hypo=True)
        filtered = so.outliers_gesd(data, outliers=2, hypo=False)
        self.assertEqual(mask.sum(), 2)
        np.testing.assert_array_equal(filtered, np.arange(6.0))

    def test_outliers_gesd_mask_aligns_with_input_order(self):
        # The mask must index the input array, not its sorted copy
        data = np.array([100.0, 0.0, 5.0, 1.0, 100.0, 4.0, 2.0, 3.0])
        mask = so.outliers_gesd(data, outliers=2, hypo=True)
        filtered = so.outliers_gesd(data, outliers=2, hypo=False)
        np.testing.assert_array_equal(
            mask, np.array([True, False, False, False, True, False, False, False])
        )
        np.testing.assert_array_equal(data[mask], [100.0, 100.0])
        # Both modes must agree on which observations are outliers
        np.testing.assert_array_equal(np.sort(data[~mask]), filtered)

    def test_cd_diagram_supports_single_rank(self):
        ranks = Series([1.0], index=["only"])
        sig_matrix = DataFrame([[1.0]], index=ranks.index, columns=ranks.index)
        output = splt.critical_difference_diagram(ranks, sig_matrix)
        self.assertEqual(len(output["markers"]), 1)
        self.assertEqual(len(output["labels"]), 1)

    def test_cd_diagram_crossbars_drawn_in_rank_order(self):
        # Issue #89: crossbar members come from a set, whose iteration order
        # is arbitrary; drawing them unsorted made the crossbar zigzag.
        index = list("abcdef")
        ranks = Series([2.1, 1.2, 4.5, 3.2, 5.7, 6.5], index=index)
        sig_matrix = DataFrame(
            [
                [0.08, 0.08, 0.01, 0.01, 0.01, 0.01],
                [0.08, 0.08, 0.08, 0.08, 0.08, 0.01],
                [0.01, 0.08, 0.08, 0.08, 0.08, 0.01],
                [0.01, 0.08, 0.08, 0.08, 0.08, 0.01],
                [0.01, 0.08, 0.08, 0.08, 0.08, 0.01],
                [0.01, 0.01, 0.01, 0.01, 0.01, 0.08],
            ],
            index=index,
            columns=index,
        )
        output = splt.critical_difference_diagram(ranks, sig_matrix)
        self.assertEqual(len(output["crossbars"]), 2)
        for lines in output["crossbars"]:
            for line in lines:
                xdata = list(line.get_xdata())
                self.assertEqual(xdata, sorted(xdata))

    def test_ordered_tests_reject_invalid_alternatives_with_guidance(self):
        data = [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]]
        calls = (
            lambda: som.test_jonckheere(data, alternative="gretaer"),
            lambda: som.test_page(np.asarray(data).T, alternative="gretaer"),
            lambda: sp.posthoc_demsar(np.asarray(data).T, control=0, alternative="gretaer"),
        )
        for call in calls:
            with self.subTest(call=call):
                with self.assertRaisesRegex(ValueError, "two-sided.*greater.*less"):
                    call()


if __name__ == "__main__":
    unittest.main()
