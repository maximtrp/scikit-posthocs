import numpy as np
import pandas as pd
import pytest

import scikit_posthocs as sp


def test_nested_range_can_block_a_locally_significant_pair():
    # Pooled residual variance = 1; ANOVA residual df = 16.
    x = [np.array([-1, -1, 0, 1, 1]) + m for m in [0, 0.05, 1.45, 5]]
    local = sp.posthoc_snk(x)
    assert local.loc[2, 3] == pytest.approx(0.04173053, abs=1e-8)
    assert local.loc[1, 3] == pytest.approx(0.08589313, abs=1e-8)
    gated = sp.posthoc_snk(x, stepwise=True)
    assert gated.loc[2, 3] == pytest.approx(local.loc[1, 3])
    assert gated.loc[2, 3] > 0.05
    assert gated.loc[1, 4] == local.loc[1, 4]


@pytest.mark.parametrize("sort", [False, True])
def test_stepwise_matches_literal_enclosure_and_preserves_labels(sort):
    # Tied means with different sample sizes; an unused category and missing values.
    x = pd.DataFrame(
        [(g, v) for g, vs in {"d": [5, 6], "b": [-1, 1], "c": [1, 2, 3],
                              "a": [-1, 0, 0, 1]}.items() for v in vs]
        + [("b", np.nan), (None, 8)], columns=["group", "value"]
    )
    x["group"] = pd.Categorical(x["group"], categories=["d", "a", "c", "b", "unused"])
    local = sp.posthoc_snk(x, "value", "group", sort)
    gated = sp.posthoc_snk(x, "value", "group", sort, stepwise=True)
    pd.testing.assert_index_equal(local.index, gated.index)
    pd.testing.assert_index_equal(local.columns, gated.columns)
    means = x.groupby("group", observed=True)["value"].mean().loc[local.index].to_numpy()
    tol = 4 * np.finfo(float).eps * np.max(np.abs(means))
    spans = {}
    for i, j in zip(*np.triu_indices(len(means), 1)):
        lo, hi = sorted((means[i], means[j]))
        spans[i, j] = set(np.flatnonzero((means >= lo - tol) & (means <= hi + tol)))
    for (i, j), span in spans.items():
        expected = max(local.iat[a, b] for (a, b), outer in spans.items() if span <= outer)
        assert gated.iat[i, j] == gated.iat[j, i] == expected
    np.testing.assert_equal(np.diag(gated), 1)
    pd.testing.assert_frame_equal(sp.posthoc_snk(x, "value", "group", sort, stepwise=False), local)


def test_stepwise_two_groups_and_all_tied():
    for samples in ([[-1, 1], [0, 2]], [[-1, 1], [-2, 2], [-3, 3]]):
        pd.testing.assert_frame_equal(sp.posthoc_snk(samples, stepwise=True), sp.posthoc_snk(samples))
