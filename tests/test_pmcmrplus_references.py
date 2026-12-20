"""Results of PMCMRplus 1.9.13 (R 4.5.3), stored by tests/pmcmrplus_references.R.

Left out, because exact calculations contradict PMCMRplus there: two-sided Dunnett p-values, the
continuity correction of the two-sided and lower-tailed Page test, and the normal version of Quade.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scikit_posthocs as sp

DESIGNS = json.loads(Path(__file__).with_name("pmcmrplus_references.json").read_text())
SIDES = {"two.sided": "two-sided", "greater": "greater", "less": "less"}
SAMPLE_POSTHOCS = {
    "conover": (sp.posthoc_conover, {}),
    "dunn": (sp.posthoc_dunn, {}),
    "nemenyi_chi": (sp.posthoc_nemenyi, {"dist": "chi"}),
    "nemenyi_tukey": (sp.posthoc_nemenyi, {"dist": "tukey"}),
    "vanwaerden": (sp.posthoc_vanwaerden, {}),
    "dscf": (sp.posthoc_dscf, {}),
    "median": (sp.posthoc_median, {}),
    "lsd": (sp.posthoc_lsd, {}),
    "scheffe": (sp.posthoc_scheffe, {}),
    "tukey": (sp.posthoc_tukey, {}),
    "snk": (sp.posthoc_snk, {}),
    "duncan": (sp.posthoc_duncan, {}),
    "games_howell": (sp.posthoc_games_howell, {}),
    "dunnett_t3": (sp.posthoc_dunnett_t3, {}),
    "tamhane": (sp.posthoc_tamhane, {}),
    "tamhane_pooled_df": (sp.posthoc_tamhane, {"welch": False}),
    "ttest": (sp.posthoc_ttest, {}),
    "ttest_welch": (sp.posthoc_ttest, {"equal_var": False}),
    "ttest_pooled": (sp.posthoc_ttest, {"pool_sd": True}),
}
BLOCK_POSTHOCS = {
    "nemenyi_friedman": (sp.posthoc_nemenyi_friedman, {}),
    "conover_friedman": (sp.posthoc_conover_friedman, {}),
    "conover_friedman_single_step": (sp.posthoc_conover_friedman, {"p_adjust": "single-step"}),
    "siegel_friedman": (sp.posthoc_siegel_friedman, {}),
    "miller_friedman": (sp.posthoc_miller_friedman, {}),
    "quade": (sp.posthoc_quade, {}),
    "durbin": (sp.posthoc_durbin, {}),
}
MELTED = {
    "melted": True,
    "y_col": "value",
    "group_col": "group",
    "block_col": "block",
    "block_id_col": "block",
}
# PMCMRplus integrates or simulates these numerically.
TOLERANCES = {"games_howell": 1e-6, "dunnett_t3": 1e-3, "dunnett": 1e-3, "hartley": 1e-2}

every_design = pytest.mark.parametrize("design", DESIGNS, ids=range(len(DESIGNS)))


def assert_matches(actual, design, name):
    expected = np.array(design["expected"][name], dtype=float)
    tolerance = TOLERANCES.get(name.split()[0], 1e-9)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=tolerance)


def pairs(matrix):
    return matrix.to_numpy()[np.triu_indices(len(matrix), 1)]


@every_design
@pytest.mark.parametrize("name", SAMPLE_POSTHOCS)
@pytest.mark.filterwarnings("ignore:Sample sizes or standard errors:UserWarning")
def test_sample_posthocs(design, name):
    function, kwargs = SAMPLE_POSTHOCS[name]
    assert_matches(pairs(function(design["samples"], **kwargs)), design, name)


@every_design
@pytest.mark.parametrize("name", BLOCK_POSTHOCS)
def test_block_posthocs(design, name):
    function, kwargs = BLOCK_POSTHOCS[name]
    assert_matches(pairs(function(np.array(design["blocks"]), **kwargs)), design, name)


@every_design
def test_incomplete_blocks(design):
    data = pd.DataFrame(design["incomplete"])

    assert_matches(pairs(sp.posthoc_durbin(data, sort=True, **MELTED)), design, "durbin_incomplete")
    assert_matches(sp.test_durbin(data, **MELTED)[:2], design, "durbin_omnibus")


@every_design
@pytest.mark.parametrize("side", SIDES)
def test_one_and_two_sided_tests(design, side):
    samples, blocks, alternative = design["samples"], np.array(design["blocks"]), SIDES[side]

    jonckheere = sp.test_jonckheere(samples, alternative=alternative, continuity=True)
    demsar = sp.posthoc_demsar(blocks, control=0, alternative=alternative, to_matrix=False)

    assert_matches(jonckheere, design, f"jonckheere {side}")
    assert_matches(demsar, design, f"demsar {side}")
    if side != "two.sided":
        dunnett = sp.posthoc_dunnett(samples, control=1, alternative=alternative, to_matrix=False)
        assert_matches(dunnett, design, f"dunnett {side}")


@every_design
@pytest.mark.filterwarnings("ignore:Maximum F-ratio test is imprecise:UserWarning")
def test_omnibus_tests(design):
    samples = design["samples"]
    np.random.seed(0)

    assert_matches(sp.test_mackwolfe(samples, p=design["peak"][0]), design, "mackwolfe")
    assert_matches(sp.test_hartley(samples)[:2], design, "hartley")
    assert_matches(sp.test_median(samples)[:2], design, "median_omnibus")
    assert_matches(
        sp.test_page(np.array(design["blocks"]), alternative="greater"), design, "page_greater"
    )


@every_design
def test_outliers(design):
    values, expected = np.array(design["outliers"]), design["expected"]
    significant = [i + 1 for i, p in enumerate(expected["gesd"]) if p < 0.05]

    assert sp.outliers_grubbs(values, hypo=True) == (expected["grubbs"][0] < 0.05)
    assert len(values) - len(sp.outliers_gesd(values, 4)) == max(significant, default=0)
