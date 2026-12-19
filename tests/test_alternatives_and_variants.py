import inspect

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import scikit_posthocs as sp

ALTERNATIVES = ["two-sided", "greater", "less"]
SAMPLES = [[1, 3, 4, 6, 9], [2, 5, 7, 8, 10, 11], [0.5, 2.5, 3.5, 5.5]]


@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_steel_alternative_matches_scipy(alternative):
    control, *treatments = SAMPLES
    expected = [
        stats.mannwhitneyu(sample, control, alternative=alternative).pvalue for sample in treatments
    ]

    actual = sp.posthoc_steel(SAMPLES, control=1, alternative=alternative, to_matrix=False)

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_dunnett_alternative_matches_scipy(alternative, monkeypatch):
    original = stats.dunnett
    seed_key = "rng" if "rng" in inspect.signature(original).parameters else "random_state"

    def seeded_dunnett(*args, **kwargs):
        return original(*args, **{**kwargs, seed_key: np.random.default_rng(731)})

    control, *treatments = SAMPLES
    expected = seeded_dunnett(*treatments, control=control, alternative=alternative).pvalue
    monkeypatch.setattr(stats, "dunnett", seeded_dunnett)

    actual = sp.posthoc_dunnett(SAMPLES, control=1, alternative=alternative, to_matrix=False)

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("alternative", ALTERNATIVES)
@pytest.mark.parametrize("sort", [False, True])
def test_demsar_alternative_matches_rank_reference(alternative, sort):
    values = np.array([[1, 2, 3], [2, 1, 3], [1, 3, 2], [1, 2, 3], [2, 3, 1]])
    data = pd.DataFrame(values, columns=["a", "b", "c"])
    n, k = values.shape
    mean_ranks = stats.rankdata(values, axis=1).mean(axis=0)
    z = (mean_ranks[1:] - mean_ranks[0]) / np.sqrt(k * (k + 1) / (6 * n))
    expected = {
        "two-sided": 2 * stats.norm.sf(abs(z)),
        "greater": stats.norm.sf(z),
        "less": stats.norm.cdf(z),
    }[alternative]

    actual = sp.posthoc_demsar(
        data, control="a", alternative=alternative, sort=sort, to_matrix=False
    )

    np.testing.assert_allclose(actual, expected)


def test_anderson_midrank_selects_the_tie_handling():
    samples = [[1, 2, 2, 3, 3, 5], [2, 3, 3, 4, 5, 5]]
    uses_variant = "variant" in inspect.signature(stats.anderson_ksamp).parameters

    def reference(midrank):
        tie_handling = (
            {"variant": "midrank" if midrank else "right"} if uses_variant else {"midrank": midrank}
        )
        # Samples this small are enumerated exactly, so no seed is needed.
        return stats.anderson_ksamp(
            samples, **tie_handling, method=stats.PermutationMethod()
        ).pvalue

    actual = [sp.posthoc_anderson(samples, midrank=m).iloc[0, 1] for m in (True, False)]

    np.testing.assert_allclose(actual, [reference(True), reference(False)])
    assert actual[0] != actual[1]
