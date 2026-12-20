# -*- coding: utf-8 -*-

import warnings
from typing import Optional, Union, List, cast
import itertools as it
import numpy as np
from numpy.typing import ArrayLike
import scipy.stats as ss
from pandas import DataFrame, Categorical, Series, unique
from scikit_posthocs._posthocs import (
    __complete_block_matrix,
    __convert_to_df,
    __convert_to_block_df,
    __drop_incomplete_blocks,
    __durbin_design_counts,
    __validate_n_permutations,
)


def _order_by_appearance(labels: Series, categories: Optional[ArrayLike] = None) -> Categorical:
    # Plain labels: rebuilding a categorical keeps its old category order.
    values = labels.to_numpy(dtype=object)
    return Categorical(
        values, categories=unique(values) if categories is None else categories, ordered=True
    )


def test_mackwolfe(
    data: Union[ArrayLike, DataFrame],
    val_col: Optional[str] = None,
    group_col: Optional[str] = None,
    p: Optional[int] = None,
    n_perm: int = 100,
    sort: bool = False,
) -> tuple[float, float]:
    """Mack-Wolfe Test for Umbrella Alternatives.

    In dose-finding studies one may assume an increasing treatment effect with
    increasing dose level. However, the test subject may actually succumb to
    toxic effects at high doses, which leads to decresing treatment
    effects [1]_, [2]_.

    The scope of the Mack-Wolfe Test is to test for umbrella alternatives for
    either a known or unknown point P (i.e. dose-level), where the peak
    (umbrella point) is present.

    Parameters
    ----------
    data : Union[List, numpy.ndarray, DataFrame]
        An array, any object exposing the array interface or a pandas
        DataFrame with data values.

    val_col : str = None
        Name of a DataFrame column that contains dependent variable values
        (test or response variable). Values should have a non-nominal scale.
        Must be specified if ``a`` is a pandas DataFrame object.

    group_col : str = None
        Name of a DataFrame column that contains independent variable values
        (grouping or predictor variable). Values should have a nominal scale
        (categorical). Must be specified if ``a`` is a pandas DataFrame object.

    p : int = None
        The a priori known peak as an ordinal number of the treatment group
        including the zero dose level, i.e. p = {0, ..., k-1}.
        Defaults to None.

    n_perm: int = 100
        Positive integer number of random permutations. The p value counts permuted
        statistics at least as large as observed and includes the observed
        ordering in both the numerator and denominator. Used only when
        ``p`` is None.

    sort : bool = False
        If ``True``, sort data by group column (category order for a categorical
        column) instead of preserving the order in which groups appear.

    Returns
    -------
    tuple[float, float]
        P value and statistic.

    Raises
    ------
    ValueError
        If fewer than two groups contain nonmissing observations, the known
        peak is outside the group range, or ``n_perm`` is not a positive integer when
        the peak is unknown.

    Notes
    -----
    For an unknown peak, permuted statistics within a relative tolerance of
    100 times the floating-point epsilon of the observed statistic are counted
    as equal to it. This avoids dropping theoretical ties due to rounding.

    References
    ----------
    .. [1] Chen, I.Y. (1991) Notes on the Mack-Wolfe and Chen-Wolfe Tests for
        Umbrella Alternatives. Biom. J., 33, 281-290.
    .. [2] Mack, G.A., Wolfe, D. A. (1981) K-sample rank tests for umbrella
        alternatives. J. Amer. Statist. Assoc., 76, 175-181.

    Examples
    --------
    >>> import scikit_posthocs as sp
    >>> x = [[22, 23, 35], [60, 59, 54], [98, 78, 50], [60, 82, 59], [22, 44, 33], [23, 21, 25]]
    >>> p_value, statistic = sp.test_mackwolfe(x, p=2)
    """
    x, _val_col, _group_col = __convert_to_df(data, val_col, group_col)
    x = x.dropna(subset=[_val_col, _group_col])

    if not sort:
        x[_group_col] = _order_by_appearance(x[_group_col])
    # Seeded permutations are reproducible only if the sort keeps the row order within groups.
    x.sort_values(by=[_group_col], ascending=True, inplace=True, kind="stable")

    k = x[_group_col].unique().size

    if k < 2:
        raise ValueError(
            "Mack-Wolfe test requires at least two groups with nonmissing observations"
        )

    if p is not None and not 0 <= p < k:
        raise ValueError(f"p must be between 0 and {k - 1}; got {p}")

    Rij = x[_val_col].rank()
    n = cast(Series, x.groupby(_group_col, observed=True)[_val_col].count())
    codes = x[_group_col].factorize(sort=False)[0]
    group_indices = [np.flatnonzero(codes == code) for code in range(k)]

    def _fn(Ri, Rj):
        ordered = np.sort(Rj)
        return np.sum(ordered.size - np.searchsorted(ordered, Ri, side="right"))

    def _ustat(ranks):
        grouped_ranks = [ranks[index] for index in group_indices]
        U = np.identity(k)

        for i in range(k):
            for j in range(i):
                U[i, j] = _fn(grouped_ranks[i], grouped_ranks[j])
                U[j, i] = _fn(grouped_ranks[j], grouped_ranks[i])

        return U

    def _ap(p, U) -> float:
        increasing = np.triu(U[: p + 1, : p + 1], k=1).sum()
        decreasing = np.tril(U[p:, p:], k=-1).sum()
        return float(increasing + decreasing)

    def _n1(p: int, n: Series) -> float:
        return np.sum(n.iloc[: p + 1])

    def _n2(p: int, n: Series) -> float:
        return np.sum(n.iloc[p:k])

    def _mean_at(p, n) -> float:
        N1 = _n1(p, n)
        N2 = _n2(p, n)
        return (N1**2.0 + N2**2.0 - np.sum(n**2.0) - n.iloc[p] ** 2.0) / 4.0

    def _var_at(p: int, n: Series) -> float:
        N1 = _n1(p, n)
        N2 = _n2(p, n)
        N = np.sum(n)

        var = (
            2.0 * (N1**3 + N2**3)
            + 3.0 * (N1**2 + N2**2)
            - np.sum(n**2 * (2 * n + 3.0))
            - n.iloc[p] ** 2.0 * (2.0 * n.iloc[p] + 3.0)
            + 12.0 * n.iloc[p] * N1 * N2
            - 12.0 * n.iloc[p] ** 2.0 * N
        ) / 72.0
        return var

    if p is not None:
        # if (x.groupby(_val_col).count() > 1).any().any():
        #    print("Ties are present")
        U = _ustat(Rij.to_numpy())
        est = _ap(p, U)
        mean = _mean_at(p, n)
        sd = np.sqrt(_var_at(p, n))
        stat = (est - mean) / sd
        p_value = ss.norm.sf(stat).item()
    else:
        n_perm = __validate_n_permutations(n_perm, "n_perm")
        rank_values = Rij.to_numpy()
        U = _ustat(rank_values)
        Ap = np.array([_ap(i, U) for i in range(k)]).ravel()
        mean = np.array([_mean_at(i, n) for i in range(k)]).ravel()
        var = np.array([_var_at(i, n) for i in range(k)]).ravel()
        A = (Ap - mean) / np.sqrt(var)
        stat = float(np.max(A))

        mt = []
        for _ in range(n_perm):
            ix = np.random.permutation(rank_values)
            uix = _ustat(ix)
            apix = np.array([_ap(i, uix) for i in range(k)])
            astarix = (apix - mean) / np.sqrt(var)
            mt.append(np.max(astarix))

        mt = np.array(mt)
        # Different maximizing peaks can round theoretically equal statistics
        # differently. Match SciPy's permutation-test tolerance for such ties.
        tolerance = 100 * np.finfo(float).eps * abs(stat)
        p_value = (np.count_nonzero(mt >= stat - tolerance) + 1) / (n_perm + 1)

    return p_value, stat


def _ordered_range_sf(statistic: float, sizes: np.ndarray, df: int) -> float:
    """Probability that any ordered contrast of equal means reaches the statistic.

    Every simulated sample has one random pair of groups that reaches it, and is weighted
    by the number of pairs that do (Owen, Maximov and Chertkov, 2019).
    """
    k = len(sizes)
    n_pairs = k * (k - 1) // 2
    threshold = statistic / np.sqrt(2.0)
    pair_probability = ss.t.sf(threshold, df)
    if n_pairs == 1 or not pair_probability > 0:
        return float(n_pairs * pair_probability)

    # Reversing the groups does not change the probability, so use the same order for both.
    n = np.array(min(sizes.tolist(), sizes[::-1].tolist()), dtype=float)
    log2_points = 15
    points = ss.qmc.Sobol(k + 3, scramble=False).random_base2(log2_points)
    points += 0.5 / len(points)

    first, second = (index[(points[:, 0] * n_pairs).astype(int)] for index in np.triu_indices(k, 1))
    t_values = ss.t.isf(points[:, 1] * pair_probability, df)
    sigma = np.sqrt(ss.chi2.ppf(points[:, 2], df + 1) / (df + t_values**2))
    means = ss.norm.ppf(points[:, 3:]) / np.sqrt(n)

    rows = np.arange(len(points))
    variance = 1.0 / n[first] + 1.0 / n[second]
    shift = t_values * sigma * np.sqrt(variance) - (means[rows, second] - means[rows, first])
    means[rows, first] -= shift / (n[first] * variance)
    means[rows, second] += shift / (n[second] * variance)

    n_reached = np.zeros(len(points))
    for j in range(1, k):
        limits = threshold * sigma[:, None] * np.sqrt(1.0 / n[:j] + 1.0 / n[j])
        n_reached += np.count_nonzero(means[:, [j]] - means[:, :j] >= limits, axis=1)
    weights = 1.0 / np.maximum(n_reached, 1.0)
    return min(1.0, float(n_pairs * pair_probability * np.mean(weights)))


def test_osrt(
    data: Union[List, np.ndarray, DataFrame],
    val_col: Optional[str] = None,
    group_col: Optional[str] = None,
    sort: bool = False,
    alternative: str = "greater",
) -> tuple[float, float, int]:
    """Hayter's one-sided studentised range test (OSRT)

    Tests a hypothesis against an ordered alternative for normal data with
    equal variances [1]_. The null hypothesis, H\\ :sub:`0`: mu_1 = mu_2 =
    ... = mu_k, is tested against H\\ :sub:`A`: mu_1 <= mu_2 <= ... <= mu_k
    (at least one inequality strict) for ``alternative="greater"``, or
    against the reversed order for ``alternative="less"``.

    Parameters
    ----------
    data : Union[List, numpy.ndarray, DataFrame]
        An array, any object exposing the array interface or a pandas
        DataFrame with data values. Groups must be given in the a priori
        hypothesized order.

    val_col : str = None
        Name of a DataFrame column that contains dependent variable values
        (test or response variable). Values should have a non-nominal scale.
        Must be specified if ``data`` is a pandas DataFrame object.

    group_col : str = None
        Name of a DataFrame column that contains independent variable values
        (grouping or predictor variable). Groups are ordered as they first
        appear in the data unless ``sort`` is True. Must be specified if
        ``data`` is a pandas DataFrame object.

    sort : bool = False
        If True, order groups by sorting ``group_col`` values (category
        order for a categorical column) instead of using their order of
        appearance. The sorted order then defines the alternative
        hypothesis.

    alternative : str = "greater"
        The alternative hypothesis, "greater" (means increase with group
        order) or "less" (means decrease with group order).

    Returns
    -------
    tuple[float, float, int]
        P value, statistic, and number of degrees of freedom.

    Notes
    -----
    The statistic is the largest signed studentised difference
    ``mean_j - mean_i`` over all group pairs ``i < j``, so it is negative when
    the means strictly follow the opposite order. P values are integrated
    numerically from Hayter's one-sided distribution for the given group
    sizes [2]_. They are deterministic, with a relative error of about 0.1%.

    References
    ----------
    .. [1] Hayter, A.J.(1990) A One-Sided Studentised Range Test for Testing
        Against a Simple Ordered Alternative, Journal of the American
        Statistical Association, 85, 778-785.
    .. [2] Owen, A.B., Maximov, Y., Chertkov, M. (2019) Importance sampling the
        union of rare events with an application to power systems analysis,
        Electronic Journal of Statistics, 13, 231-254.

    Examples
    --------
    >>> import scikit_posthocs as sp
    >>> import pandas as pd
    >>> x = pd.DataFrame({"a": [1,2,3,5,1], "b": [12,31,54,62,12], "c": [10,12,6,74,11]})
    >>> x = x.melt(var_name='groups', value_name='values')
    >>> sp.test_osrt(x, val_col='values', group_col='groups')
    """
    if alternative not in {"greater", "less"}:
        raise ValueError("alternative must be one of 'greater' or 'less'")

    x, _val_col, _group_col = __convert_to_df(data, val_col, group_col)
    x = x.dropna(subset=[_val_col, _group_col])

    if not sort:
        x[_group_col] = _order_by_appearance(x[_group_col])

    x.sort_values(by=[_group_col], ascending=True, inplace=True)

    groups = x[_group_col].unique()
    k = groups.size
    n = len(x.index)
    df = n - k
    if k < 2:
        raise ValueError("OSRT requires at least two groups with nonmissing observations")
    if df < 1:
        raise ValueError("OSRT requires more observations than groups")

    x_grouped = x.groupby(_group_col, observed=True)[_val_col]
    xi = x_grouped.mean()
    ni = x_grouped.count()
    means = xi.reindex(groups).to_numpy()
    counts = ni.reindex(groups).to_numpy()

    residuals = x[_val_col] - x_grouped.transform("mean")
    sigma = np.sqrt(np.sum(residuals**2.0) / df)

    def compare(i, j):
        dif = means[j] - means[i]
        if alternative == "less":
            dif = -dif
        A = sigma / np.sqrt(2.0) * np.sqrt(1.0 / counts[j] + 1.0 / counts[i])
        qval = dif / A
        return qval

    stat = max(compare(i, j) for i, j in it.combinations(range(k), 2))
    pval = _ordered_range_sf(stat, counts, df)
    return pval, stat, df


def test_durbin(
    data: Union[List, np.ndarray, DataFrame],
    y_col: Optional[Union[str, int]] = None,
    group_col: Optional[Union[str, int]] = None,
    block_col: Optional[Union[str, int]] = None,
    block_id_col: Optional[Union[str, int]] = None,
    melted: bool = False,
    sort: bool = True,
) -> tuple[float, float, int]:
    """Durbin's test whether k groups (or treatments) in a two-way
    balanced incomplete block design (BIBD) have identical effects. See
    references for additional information [1]_, [2]_.

    Parameters
    ----------
    data : Union[List, np.ndarray, DataFrame]
        An array, any object exposing the array interface or a pandas
        DataFrame with data values.

        If ``melted`` argument is set to False (default), ``a`` is a typical
        matrix of block design, i.e. rows are blocks, and columns are groups.
        In this case, you do not need to specify col arguments.

        If ``a`` is an array and ``melted`` is set to True,
        y_col, block_col and group_col must specify the indices of columns
        containing elements of correspondary type.

        If ``a`` is a Pandas DataFrame and ``melted`` is set to True,
        y_col, block_col and group_col must specify columns names (string).

    y_col : Union[str, int] = None
        Must be specified if ``a`` is a melted pandas DataFrame object.
        Name of the column that contains y data.

    group_col : Union[str, int] = None
        Must be specified if ``a`` is a melted pandas DataFrame object.
        Name of the column that contains group names.

    block_col : Union[str, int] = None
        Must be specified if ``a`` is a melted pandas DataFrame object.
        Name of the column that contains block names.

    block_id_col : Union[str, int] = None
        Must be specified if ``a`` is a melted pandas DataFrame object.
        Name of the column that contains identifiers of block names.
        In most cases, this is the same as `block_col` except for those
        cases when you have multiple instances of the same blocks.

    melted : bool = False
        Specifies if data are given as melted columns "y", "blocks", and
        "groups".

    sort : bool = True
        If True, sort data by block and group columns.

    Returns
    -------
    tuple[float, float, int]
        P value, statistic, and number of degrees of freedom.

    Notes
    -----
    Rows with missing measurements, treatment labels, or block identifiers are
    excluded. Counts use the remaining observations, so wholly missing blocks
    and treatments are ignored. The retained design must have equal block
    sizes, equal treatment replication, and equal pairwise concurrence.

    References
    ----------
    .. [1] N. A. Heckert, J. J. Filliben. (2003) NIST Handbook 148: Dataplot Reference
        Manual, Volume 2: Let Subcommands and Library Functions. National Institute of
        Standards and Technology Handbook Series, June 2003.
    .. [2] W. J. Conover (1999), Practical nonparametric Statistics,
        3rd. edition, Wiley.

    Examples
    --------
    >>> import numpy as np
    >>> import scikit_posthocs as sp
    >>> x = np.array([[31,27,24],[31,28,31],[45,29,46],[21,18,48],[42,36,46],[32,17,40]])
    >>> sp.test_durbin(x)
    """
    matrix = __complete_block_matrix(data, melted, sort)
    if matrix is not None:
        values, _ = matrix
        b, t = values.shape
        ranks = ss.rankdata(values, axis=1, method="average").astype(float)
        rank_sums = ranks.sum(axis=0)
        A = float(np.sum(ranks**2.0))
        C = float(b * t * (t + 1.0) ** 2.0) / 4.0
        D = float(np.sum(rank_sums**2.0)) - b * C
        stat = (t - 1.0) / (A - C) * D
        df = t - 1
        return ss.chi2.sf(stat, df).item(), stat, df

    x, _y_col, _group_col, _block_col, _block_id_col = __convert_to_block_df(
        data, y_col, group_col, block_col, block_id_col, melted
    )

    x = x.dropna(subset=[_y_col, _group_col, _block_id_col])
    t, b, r, k = __durbin_design_counts(x, _group_col, _block_id_col)

    x["y_ranks"] = x.groupby(_block_id_col, observed=True)[_y_col].rank()
    rs = x.groupby(_group_col, observed=True)["y_ranks"].sum().to_numpy()

    A = float(np.sum(x["y_ranks"] ** 2.0))
    C = float(b * k * (k + 1) ** 2.0) / 4.0
    D = float(np.sum(rs**2.0)) - r * C
    T1 = (t - 1.0) / (A - C) * D
    stat = T1
    df = t - 1
    pval = ss.chi2.sf(stat, df).item()

    return pval, stat, df


def test_jonckheere(
    data: Union[ArrayLike, DataFrame],
    val_col: Optional[str] = None,
    group_col: Optional[str] = None,
    alternative: str = "two-sided",
    continuity: bool = False,
    sort: bool = False,
) -> tuple[float, float]:
    """Jonckheere-Terpstra test for ordered alternatives.

    The null hypothesis, H\\ :sub:`0`: theta_1 = theta_2 = ... = theta_k, is
    tested against a simple order hypothesis,
    H\\ :sub:`A`: theta_1 <= theta_2 <= ... <= theta_k (theta_1 < theta_k), where
    groups are ordered as they first appear in the data unless `sort` is
    True [1]_.

    Parameters
    ----------
    data : Union[List, numpy.ndarray, DataFrame]
        An array, any object exposing the array interface or a pandas
        DataFrame with data values.

    val_col : str = None
        Name of a DataFrame column that contains dependent variable values
        (test or response variable). Values should have a non-nominal scale.
        Must be specified if ``data`` is a pandas DataFrame object.

    group_col : str = None
        Name of a DataFrame column that contains independent variable values
        (grouping or predictor variable), given in the a priori hypothesized
        order. Must be specified if ``data`` is a pandas DataFrame object.

    alternative : str = "two-sided"
        The alternative hypothesis, one of "two-sided", "greater", or
        "less".

    continuity : bool = False
        Whether to apply a continuity correction, as for Kendall's tau.

    sort : bool = False
        If True, sort data by group_col (category order for a categorical
        column) instead of preserving the order in which groups appear in
        the data.

    Returns
    -------
    tuple[float, float]
        P value and z statistic.

    Notes
    -----
    P values are computed from the standard normal distribution. In the
    presence of ties, the standard deviation of the Jonckheere-Terpstra
    statistic is corrected following Kloke and McKean (2015) [2]_.
    At least two groups must contain nonmissing observations. If all
    observations are equal, the statistic is zero and the p value is one.

    References
    ----------
    .. [1] A. R. Jonckheere (1954), A distribution-free k-sample test
        against ordered alternatives, Biometrika, 41, 133-145.
    .. [2] J. Kloke, J. W. McKean (2015), Nonparametric statistical methods
        using R, Boca Raton, FL: Chapman & Hall/CRC.

    Examples
    --------
    >>> import scikit_posthocs as sp
    >>> x = [[22, 23, 35], [60, 59, 54], [98, 78, 50]]
    >>> sp.test_jonckheere(x)
    """
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be one of 'two-sided', 'greater', or 'less'")

    x, _val_col, _group_col = __convert_to_df(data, val_col, group_col)
    x = x.dropna(subset=[_val_col, _group_col])

    if not sort:
        x[_group_col] = _order_by_appearance(x[_group_col])
    x = x.sort_values(by=[_group_col], ascending=True)

    groups = x[_group_col].unique()
    k = groups.size
    if k < 2:
        raise ValueError(
            "Jonckheere-Terpstra test requires at least two groups with nonmissing observations"
        )
    n = len(x.index)
    nij = x.groupby(_group_col, observed=True)[_val_col].count()
    grouped_vals = [
        np.sort(x.loc[x[_group_col] == g, _val_col].dropna().to_numpy()) for g in groups
    ]

    def uij(xi, xj):
        left = np.searchsorted(xj, xi, side="left")
        right = np.searchsorted(xj, xi, side="right")
        return np.sum(xj.size - right) + 0.5 * np.sum(right - left)

    J = 0.0
    for i in range(k - 1):
        for j in range(i + 1, k):
            J += uij(grouped_vals[i], grouped_vals[j])

    nij_arr = nij.to_numpy().astype(float)
    mu = (n**2.0 - np.sum(nij_arr**2.0)) / 4.0
    S = J - mu

    ranks = ss.rankdata(x[_val_col])
    ties = np.unique(ranks, return_counts=True)[1]
    has_ties = np.any(ties > 1)

    if not has_ties:
        s = np.sqrt(
            (n**2.0 * (2.0 * n + 3.0) - np.sum(nij_arr**2.0 * (2.0 * nij_arr + 3.0))) / 72.0
        )
    else:
        warnings.warn(
            "Ties are present. Jonckheere z was corrected for ties.",
            UserWarning,
            stacklevel=2,
        )
        if ties.size == 1:
            return 1.0, 0.0
        nt = np.unique(x[_val_col], return_counts=True)[1].astype(float)
        s = np.sqrt(
            (
                n * (n - 1.0) * (2.0 * n + 5.0)
                - np.sum(nij_arr * (nij_arr - 1.0) * (2.0 * nij_arr + 5.0))
                - np.sum(nt * (nt - 1.0) * (2.0 * nt + 5.0))
            )
            / 72.0
            + (
                np.sum(nij_arr * (nij_arr - 1.0) * (nij_arr - 2.0))
                * np.sum(nt * (nt - 1.0) * (nt - 2.0))
            )
            / (36.0 * n * (n - 1.0) * (n - 2.0))
            + (np.sum(nij_arr * (nij_arr - 1.0)) * np.sum(nt * (nt - 1.0))) / (8.0 * n * (n - 1.0))
        )

    if continuity:
        S = np.sign(S) * (np.abs(S) - 0.5)

    stat = S / s

    if alternative == "two-sided":
        pval = 2.0 * min(ss.norm.sf(np.abs(stat)), 0.5)
    elif alternative == "greater":
        pval = ss.norm.sf(stat)
    else:
        pval = ss.norm.cdf(stat)

    return float(pval), float(stat)


def _page_result(rank_sums, n, k, alternative):
    """Standardize Page's L with a continuity correction for the requested tail."""
    L = float(np.sum(rank_sums * np.arange(1, k + 1)))
    mean = n * k * (k + 1.0) ** 2.0 / 4.0
    variance = n * k**2.0 * (k + 1.0) * (k**2.0 - 1.0) / 144.0
    centered = L - mean
    if alternative == "two-sided":
        centered -= 0.5 * np.sign(centered)
    elif alternative == "greater":
        centered -= 0.5
    else:
        centered += 0.5
    stat = centered / np.sqrt(variance)
    if alternative == "two-sided":
        pval = 2.0 * ss.norm.sf(np.abs(stat))
    elif alternative == "greater":
        pval = ss.norm.sf(stat)
    else:
        pval = ss.norm.cdf(stat)
    return float(pval), float(stat)


def test_page(
    data: Union[ArrayLike, DataFrame],
    y_col: Optional[Union[str, int]] = None,
    group_col: Optional[Union[str, int]] = None,
    block_col: Optional[Union[str, int]] = None,
    block_id_col: Optional[Union[str, int]] = None,
    alternative: str = "two-sided",
    melted: bool = False,
    sort: bool = False,
) -> tuple[float, float]:
    """Page's ordered aligned rank sum test for a randomized complete block
    design against an a priori ordered alternative (group order is taken
    from the natural order of `group_col`, i.e. the order in which groups
    appear in the data / columns, unless `sort` is True) [1]_.

    Parameters
    ----------
    data : Union[List, np.ndarray, DataFrame]
        An array, any object exposing the array interface or a pandas
        DataFrame with data values.

        If ``melted`` is set to False (default), ``data`` is a typical
        matrix of block design, i.e. rows are blocks, and columns are
        groups given in the a priori hypothesized order. In this case, you
        do not need to specify col arguments.

        If ``data`` is an array and ``melted`` is set to True, y_col,
        block_col and group_col must specify the indices of columns
        containing elements of correspondary type.

        If ``data`` is a Pandas DataFrame and ``melted`` is set to True,
        y_col, block_col and group_col must specify columns names (string).

    y_col : Union[str, int] = None
        Must be specified if ``data`` is a melted pandas DataFrame object.
        Name of the column that contains y data.

    group_col : Union[str, int] = None
        Must be specified if ``data`` is a melted pandas DataFrame object.
        Name of the column that contains group names, in the a priori
        hypothesized order.

    block_col : Union[str, int] = None
        Must be specified if ``data`` is a melted pandas DataFrame object.
        Name of the column that contains block names.

    block_id_col : Union[str, int] = None
        Must be specified if ``data`` is a melted pandas DataFrame object.
        Name of the column that contains identifiers of block names.

    alternative : str = "two-sided"
        The alternative hypothesis, one of "two-sided", "greater", or
        "less".

    melted : bool = False
        Specifies if data are given as melted columns "y", "blocks", and
        "groups".

    sort : bool = False
        If True, sort data by group_col (category order for a categorical
        column) instead of preserving the order in which groups appear in
        the data.

    Returns
    -------
    tuple[float, float]
        P value and z statistic.

    Notes
    -----
    P values are computed from the standard normal distribution, with a
    continuity correction following the requested tail (Sachs 1997).
    For a two-sided test, the correction moves towards the null mean.
    Incomplete blocks are excluded in their entirety. At least one complete
    block and two treatments must remain; otherwise a ValueError is raised.

    References
    ----------
    .. [1] E. B. Page (1963), Ordered hypotheses for multiple treatments: A
        significance test for linear ranks, Journal of the American
        Statistical Association, 58, 216-230.

    Examples
    --------
    >>> import scikit_posthocs as sp
    >>> import numpy as np
    >>> x = np.array([[31,27,24],[31,28,31],[45,29,46],[21,18,48],[42,36,46],[32,17,40]])
    >>> sp.test_page(x, alternative="greater")
    """
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be one of 'two-sided', 'greater', or 'less'")

    matrix = __complete_block_matrix(data, melted, sort)
    if matrix is not None:
        values, _ = matrix
        n, k = values.shape
        rank_sums = ss.rankdata(values, axis=1, method="average").astype(float).sum(axis=0)
        return _page_result(rank_sums, n, k, alternative)

    x, _y_col, _group_col, _block_col, _block_id_col = __convert_to_block_df(
        data, y_col, group_col, block_col, block_id_col, melted
    )

    groups = unique(x[_group_col].dropna().to_numpy(dtype=object))
    x = __drop_incomplete_blocks(x, _y_col, _group_col, _block_id_col)
    if not sort:
        x[_group_col] = _order_by_appearance(x[_group_col], groups)
    x = x.sort_values(by=[_block_id_col, _group_col], ascending=True)

    groups = x[_group_col].unique()
    blocks = x[_block_id_col].unique()
    k = len(groups)
    n = len(blocks)

    x["y_ranks"] = x.groupby(_block_id_col, observed=True)[_y_col].rank()
    r_sum = x.groupby(_group_col, observed=True)["y_ranks"].sum().to_numpy()

    return _page_result(r_sum, n, k, alternative)


def test_hartley(
    data: Union[ArrayLike, DataFrame],
    val_col: Optional[str] = None,
    group_col: Optional[str] = None,
    n_perm: int = 100000,
    sort: bool = False,
) -> tuple[float, float, int]:
    """Hartley's maximum F-ratio test of homogeneity of variances.

    Tests the null hypothesis that the variances in each of the groups are
    equal, against the alternative that at least one differs [1]_.

    Parameters
    ----------
    data : Union[List, numpy.ndarray, DataFrame]
        An array, any object exposing the array interface or a pandas
        DataFrame with data values.

    val_col : str = None
        Name of a DataFrame column that contains dependent variable values
        (test or response variable). Values should have a non-nominal scale.
        Must be specified if ``data`` is a pandas DataFrame object.

    group_col : str = None
        Name of a DataFrame column that contains independent variable values
        (grouping or predictor variable). Must be specified if ``data`` is a
        pandas DataFrame object.

    n_perm : int = 100000
        Positive integer number of Monte Carlo samples used to approximate
        the null distribution of the maximum F-ratio statistic.

    sort : bool = False
        If True, sort data by group_col.

    Returns
    -------
    tuple[float, float, int]
        P value, F-max statistic, and degrees of freedom (of the
        minimum-variance group).

    Notes
    -----
    Hartley's test requires a (nearly) balanced design; a warning is issued
    otherwise. The p value is approximated by Monte Carlo simulation of `k`
    independent chi-squared(df) variables (df taken from the
    minimum-variance group, following PMCMRplus), rather than PMCMRplus's
    exact `pmaxFratio` distribution (which has no scipy equivalent).
    Missing observations and groups containing only missing observations are
    excluded. At least two groups with two finite observations each are
    required. If all group variances are zero, a ValueError is raised; a
    single zero-variance group gives an infinite F-ratio and a zero p value.

    References
    ----------
    .. [1] H. O. Hartley (1950), The maximum F-ratio as a short cut test for
        heterogeneity of variance, Biometrika, 37, 308-312.

    Examples
    --------
    >>> import scikit_posthocs as sp
    >>> x = [[1,2,3,5,1], [12,31,54,62,12], [10,12,6,74,11]]
    >>> sp.test_hartley(x)
    """
    n_perm = __validate_n_permutations(n_perm, "n_perm")
    x, _val_col, _group_col = __convert_to_df(data, val_col, group_col)
    x = x.dropna(subset=[_val_col, _group_col])
    x = x.sort_values(by=[_group_col], ascending=True) if sort else x

    ni = x.groupby(_group_col, observed=True)[_val_col].count().to_numpy(dtype=np.int64)
    k = ni.size
    if k < 2:
        raise ValueError("Hartley's test requires at least two groups with nonmissing observations")
    if np.any(ni < 2):
        raise ValueError("Hartley's test requires at least two observations in each group")
    values = x[_val_col].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("Hartley's test requires finite observations")
    # A common scale cancels from the variance ratio and prevents squaring
    # very large or small observations from overflowing or underflowing.
    # A power of two does not introduce rounding into ordinary observations.
    scale = np.max(np.abs(values))
    if scale:
        _, exponent = np.frexp(scale)
        x[_val_col] = np.ldexp(values, -exponent)
    var = x.groupby(_group_col, observed=True)[_val_col].var().to_numpy(dtype=float)
    if not np.any(var > 0):
        raise ValueError("Hartley's test requires at least one nonzero group variance")

    if np.any(ni != ni[0]):
        warnings.warn(
            "Maximum F-ratio test is imprecise for unbalanced designs.",
            UserWarning,
            stacklevel=2,
        )

    df = int(ni[np.argmin(var)] - 1)
    if np.min(var) == 0:
        return 0.0, np.inf, df
    stat = float(np.max(var) / np.min(var))

    exceedances = 0
    batch_size = 10000
    for start in range(0, n_perm, batch_size):
        batch = min(batch_size, n_perm - start)
        sim = ss.chi2.rvs(df, size=(batch, k))
        exceedances += np.count_nonzero(sim.max(axis=1) / sim.min(axis=1) >= stat)
    pval = float(exceedances / n_perm)

    return pval, stat, df


def test_median(
    data: Union[ArrayLike, DataFrame],
    val_col: Optional[str] = None,
    group_col: Optional[str] = None,
    correction: bool = False,
    sort: bool = False,
) -> tuple[float, float, int]:
    """Brown-Mood median test.

    Tests the null hypothesis that all groups share a common population
    median, against the alternative that at least one differs [1]_.

    Parameters
    ----------
    data : Union[List, numpy.ndarray, DataFrame]
        An array, any object exposing the array interface or a pandas
        DataFrame with data values.

    val_col : str = None
        Name of a DataFrame column that contains dependent variable values
        (test or response variable). Values should have a non-nominal scale.
        Must be specified if ``data`` is a pandas DataFrame object.

    group_col : str = None
        Name of a DataFrame column that contains independent variable values
        (grouping or predictor variable). Must be specified if ``data`` is a
        pandas DataFrame object.

    correction : bool = False
        Whether to apply Yates' continuity correction in the underlying
        chi-squared test.

    sort : bool = False
        If True, sort data by group_col.

    Returns
    -------
    tuple[float, float, int]
        P value, chi-squared statistic, and degrees of freedom.

    Notes
    -----
    Observations are classified as above or at-or-below the grand median
    (computed once, from the pooled sample) and compared across groups with
    Pearson's chi-squared test of independence.

    References
    ----------
    .. [1] G. W. Brown, A. M. Mood (1951), On median tests for linear
        hypotheses, Proceedings of the Second Berkeley Symposium on
        Mathematical Statistics and Probability, University of California
        Press, 159-166.

    Examples
    --------
    >>> import scikit_posthocs as sp
    >>> x = [[1,2,3,5,1], [12,31,54,62,12], [10,12,6,74,11]]
    >>> sp.test_median(x)
    """
    x, _val_col, _group_col = __convert_to_df(data, val_col, group_col)
    x = x.sort_values(by=[_group_col], ascending=True) if sort else x

    grand_median = x[_val_col].median()
    x_grouped = x.groupby(_group_col, observed=True)[_val_col]
    n_gt = (
        x[_val_col]
        .gt(grand_median)
        .groupby(x[_group_col], observed=True)
        .sum()
        .to_numpy(dtype=np.int64)
    )
    n_total = x_grouped.count().to_numpy(dtype=np.int64)
    n_le = n_total - n_gt

    table = np.column_stack([n_gt, n_le])
    stat, pval, dof, _ = ss.chi2_contingency(table, correction=correction)

    return float(pval), float(stat), int(dof)
