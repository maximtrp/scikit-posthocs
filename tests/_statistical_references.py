"""Textbook definitions of the tests, written without the package's formulas or helpers."""

from itertools import combinations

import numpy as np
from scipy import stats


def ranks_of(samples):
    """Split the pooled midranks back into groups."""
    return np.split(
        stats.rankdata(np.concatenate(samples)), np.cumsum([len(s) for s in samples])[:-1]
    )


def pairwise(k, pvalue):
    matrix = np.eye(k)
    for i, j in combinations(range(k), 2):
        matrix[i, j] = matrix[j, i] = pvalue(i, j)
    return matrix


def ordered_range_sf(statistic, sizes, df):
    """Draw the means in order, keeping each within reach of all earlier ones (Genz, 1992)."""
    sizes = np.asarray(sizes, dtype=float)
    points = stats.qmc.Sobol(len(sizes), scramble=False).random_base2(13) + 0.5 / 2**13
    limit = statistic * np.sqrt(stats.chi2.ppf(points[:, 0], df) / df / 2)
    means = [stats.norm.ppf(points[:, 1]) / np.sqrt(sizes[0])]
    within = np.ones(len(points))
    for j in range(1, len(sizes)):
        reach = [m + limit * np.sqrt(1 / n + 1 / sizes[j]) for m, n in zip(means, sizes)]
        inside = stats.norm.cdf(np.min(reach, axis=0) * np.sqrt(sizes[j]))
        within *= inside
        if j + 1 < len(sizes):
            level = np.maximum(points[:, j + 1] * inside, 1e-300)
            means.append(stats.norm.ppf(level) / np.sqrt(sizes[j]))
    return 1 - within.mean()


def mean_contrasts(samples):
    """Absolute mean differences and the matching sums of reciprocal sizes."""
    means = [np.mean(s) for s in samples]
    sizes = [len(s) for s in samples]
    return (
        lambda i, j: abs(means[i] - means[j]),
        lambda i, j: 1 / sizes[i] + 1 / sizes[j],
    )


def within_variance(samples):
    df = sum(map(len, samples)) - len(samples)
    return sum(((s - np.mean(s)) ** 2).sum() for s in samples) / df, df


def welch(first, second):
    v1, v2 = np.var(first, ddof=1) / len(first), np.var(second, ddof=1) / len(second)
    df = (v1 + v2) ** 2 / (v1**2 / (len(first) - 1) + v2**2 / (len(second) - 1))
    return abs(np.mean(first) - np.mean(second)) / np.sqrt(v1 + v2), df


def dunn(samples):
    scores = ranks_of(samples)
    gap, size = mean_contrasts(scores)
    variance = np.var(np.concatenate(scores), ddof=1)
    return pairwise(
        len(samples), lambda i, j: 2 * stats.norm.sf(gap(i, j) / np.sqrt(variance * size(i, j)))
    )


def nemenyi(samples):
    scores = ranks_of(samples)
    k, (gap, size) = len(samples), mean_contrasts(scores)
    variance = np.var(np.concatenate(scores), ddof=1)
    return pairwise(k, lambda i, j: stats.chi2.sf(gap(i, j) ** 2 / (variance * size(i, j)), k - 1))


def nemenyi_tukey(samples):
    k, (gap, size) = len(samples), mean_contrasts(ranks_of(samples))
    n = sum(map(len, samples))
    variance = n * (n + 1) / 24
    return pairwise(
        k,
        lambda i, j: stats.studentized_range.sf(
            gap(i, j) / np.sqrt(variance * size(i, j)), k, np.inf
        ),
    )


def _scores_t_test(scores):
    """Conover's t test: an LSD test applied to rank or normal scores."""
    gap, size = mean_contrasts(scores)
    variance, df = within_variance(scores)
    return pairwise(
        len(scores), lambda i, j: 2 * stats.t.sf(gap(i, j) / np.sqrt(variance * size(i, j)), df)
    )


def conover(samples):
    return _scores_t_test(ranks_of(samples))


def vanwaerden(samples):
    n = sum(map(len, samples))
    scores = [stats.norm.ppf(r / (n + 1)) for r in ranks_of(samples)]
    gap, size = mean_contrasts(scores)
    # The test fixes the overall mean score at zero, which ties can shift slightly.
    total = sum((s**2).sum() for s in scores)
    between = sum(s.sum() ** 2 / len(s) for s in scores)
    df = n - len(samples)
    variance = (total - between) / df
    return pairwise(
        len(samples), lambda i, j: 2 * stats.t.sf(gap(i, j) / np.sqrt(variance * size(i, j)), df)
    )


def dscf(samples):
    def pvalue(i, j):
        first, second = samples[i], samples[j]
        u = sum((y > x) + (y == x) / 2 for x in first for y in second)
        pooled = stats.rankdata(np.concatenate([first, second]))
        variance = len(first) * len(second) * np.var(pooled, ddof=1) / len(pooled)
        z = abs(u - len(first) * len(second) / 2) / np.sqrt(variance)
        return stats.studentized_range.sf(z * np.sqrt(2), len(samples), np.inf)

    return pairwise(len(samples), pvalue)


def dunnett_t3(samples):
    k = len(samples)
    m = k * (k - 1) // 2

    def pvalue(i, j):
        t, df = welch(samples[i], samples[j])
        df = np.round(df)
        # Average the maximum modulus of m normals over chi(df), on a log scale.
        log_scale = np.linspace(-60, np.log(np.sqrt(df) + 40), 8001)
        chi = np.exp(log_scale)
        with np.errstate(divide="ignore"):
            tail = -np.expm1(m * np.log1p(-2 * stats.norm.sf(t * chi / np.sqrt(df))))
        return np.sum(tail * stats.chi.pdf(chi, df) * chi) * (log_scale[1] - log_scale[0])

    return pairwise(k, pvalue)


def mannwhitney(samples):
    return pairwise(len(samples), lambda i, j: stats.mannwhitneyu(samples[i], samples[j]).pvalue)


def student(samples):
    return pairwise(len(samples), lambda i, j: stats.ttest_ind(samples[i], samples[j]).pvalue)


def welch_t(samples):
    def pvalue(i, j):
        t, df = welch(samples[i], samples[j])
        return 2 * stats.t.sf(t, df)

    return pairwise(len(samples), pvalue)


def tamhane(samples):
    m = len(samples) * (len(samples) - 1) / 2
    adjust = np.vectorize(lambda p: p if p == 1 else -np.expm1(m * np.log1p(-p)))
    return adjust(welch_t(samples))


def tamhane_pooled_df(samples):
    m = len(samples) * (len(samples) - 1) / 2

    def pvalue(i, j):
        t, _ = welch(samples[i], samples[j])
        p = 2 * stats.t.sf(t, len(samples[i]) + len(samples[j]) - 2)
        return -np.expm1(m * np.log1p(-p))

    return pairwise(len(samples), pvalue)


def games_howell(samples):
    def pvalue(i, j):
        t, df = welch(samples[i], samples[j])
        return stats.studentized_range.sf(t * np.sqrt(2), len(samples), df)

    return pairwise(len(samples), pvalue)


def lsd(samples):
    return _scores_t_test(samples)


def scheffe(samples):
    k, (gap, size) = len(samples), mean_contrasts(samples)
    variance, df = within_variance(samples)
    return pairwise(
        k, lambda i, j: stats.f.sf(gap(i, j) ** 2 / (variance * size(i, j) * (k - 1)), k - 1, df)
    )


def tukey(samples):
    return stats.tukey_hsd(*samples).pvalue


def _spanned_means(samples):
    positions = stats.rankdata([np.mean(s) for s in samples], method="ordinal")
    return lambda i, j: 1 + abs(positions[i] - positions[j])


def snk(samples):
    gap, size = mean_contrasts(samples)
    variance, df = within_variance(samples)
    span = _spanned_means(samples)
    return pairwise(
        len(samples),
        lambda i, j: stats.studentized_range.sf(
            gap(i, j) / np.sqrt(variance * size(i, j) / 2), span(i, j), df
        ),
    )


def duncan(samples):
    gap, _ = mean_contrasts(samples)
    variance, df = within_variance(samples)
    span = _spanned_means(samples)
    scale = np.sqrt(variance / stats.hmean([len(s) for s in samples]))

    def pvalue(i, j):
        p = stats.studentized_range.sf(gap(i, j) / scale, span(i, j), df)
        return -np.expm1(np.log1p(-p) / (span(i, j) - 1))

    return pairwise(len(samples), pvalue)


def above_grand_median(samples):
    median = np.median(np.concatenate(samples))
    above = [int(np.sum(s > median)) for s in samples]
    return np.array([[a, len(s) - a] for a, s in zip(above, samples)])


def median(samples):
    table = above_grand_median(samples)

    def pvalue(i, j):
        pair = table[[i, j]]
        if not pair.sum(axis=0).all():
            return 1.0
        return stats.chi2_contingency(pair, correction=False).pvalue

    return pairwise(len(samples), pvalue)


def block_ranks(values):
    return np.array(
        [
            [sum(x < y for x in row) + (sum(x == y for x in row) + 1) / 2 for y in row]
            for row in values
        ]
    )


def _friedman_z(values):
    n, k = values.shape
    means = block_ranks(values).mean(axis=0)
    return lambda i, j: abs(means[i] - means[j]) / np.sqrt(k * (k + 1) / (6 * n))


def siegel_friedman(values):
    z = _friedman_z(values)
    return pairwise(values.shape[1], lambda i, j: 2 * stats.norm.sf(z(i, j)))


def nemenyi_friedman(values):
    k, z = values.shape[1], _friedman_z(values)
    return pairwise(k, lambda i, j: stats.studentized_range.sf(z(i, j) * np.sqrt(2), k, np.inf))


def miller_friedman(values):
    k, z = values.shape[1], _friedman_z(values)
    return pairwise(k, lambda i, j: stats.chi2.sf(z(i, j) ** 2, k - 1))


def _conover_friedman_t(values):
    """Conover (1999), p. 371."""
    n, k = values.shape
    ranks = block_ranks(values)
    sums, df = ranks.sum(axis=0), (n - 1) * (k - 1)
    error = 2 * (n * (ranks**2).sum() - (sums**2).sum()) / df
    return (lambda i, j: abs(sums[i] - sums[j]) / np.sqrt(error)), df


def conover_friedman(values):
    t, df = _conover_friedman_t(values)
    return pairwise(values.shape[1], lambda i, j: 2 * stats.t.sf(t(i, j), df))


def conover_friedman_single_step(values):
    k, (t, _) = values.shape[1], _conover_friedman_t(values)
    return pairwise(k, lambda i, j: stats.studentized_range.sf(t(i, j) * np.sqrt(2), k, np.inf))


def _quade_scores(values):
    weights = stats.rankdata([max(row) - min(row) for row in values])
    return weights[:, None] * (block_ranks(values) - (values.shape[1] + 1) / 2)


def quade_t(values):
    b, k = values.shape
    scores = _quade_scores(values)
    sums, df = scores.sum(axis=0), (b - 1) * (k - 1)
    error = 2 * (b * (scores**2).sum() - (sums**2).sum()) / df
    return pairwise(k, lambda i, j: 2 * stats.t.sf(abs(sums[i] - sums[j]) / np.sqrt(error), df))


def quade_normal(values):
    k = values.shape[1]
    scores = _quade_scores(values)
    # Within a block, permuted scores have covariance -variance / (k - 1).
    variance = 2 * sum(row.var() * k / (k - 1) for row in scores)
    sums = scores.sum(axis=0)
    return pairwise(k, lambda i, j: 2 * stats.norm.sf(abs(sums[i] - sums[j]) / np.sqrt(variance)))
