"""P-values of simulated and resampled tests checked against exact null distributions."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import integrate, stats

import scikit_posthocs as sp


def largest_variance_ratio_sf(ratio, df, k):
    """Integrate over the quantile of the smallest of k independent chi-squares."""

    def others_within_ratio(level):
        upper = stats.chi2.cdf(ratio * stats.chi2.ppf(level, df), df)
        return (upper - level) ** (k - 1)

    return 1 - k * integrate.quad(others_within_ratio, 0, 1, limit=200)[0]


@pytest.mark.parametrize(("k", "critical_value"), [(2, 9.60), (3, 15.5), (4, 20.6), (5, 25.2)])
def test_hartley_reference_reproduces_the_published_table(k, critical_value):
    assert largest_variance_ratio_sf(critical_value, 4, k) == pytest.approx(0.05, abs=3e-4)


@pytest.mark.parametrize("seed", range(12))
def test_hartley_simulation_matches_the_exact_distribution(seed):
    rng = np.random.default_rng(seed)
    k, size = int(rng.integers(2, 7)), int(rng.integers(3, 12))
    samples = rng.normal(scale=rng.uniform(1, 2, size=(k, 1)), size=(k, size))
    np.random.seed(seed)

    p_value, ratio, df = sp.test_hartley(list(samples))

    variances = samples.var(axis=1, ddof=1)
    expected = largest_variance_ratio_sf(variances.max() / variances.min(), size - 1, k)
    assert ratio == pytest.approx(variances.max() / variances.min())
    assert df == size - 1
    standard_error = math.sqrt(expected * (1 - expected) / 100_000)
    assert abs(p_value - expected) < 5 * standard_error + 1e-5


def dunnett_sf(statistic, control_size, sizes, df, alternative):
    """Integrate over the control mean and the pooled standard deviation."""
    z, z_weights = np.polynomial.hermite_e.hermegauss(80)
    level, level_weights = np.polynomial.legendre.leggauss(80)
    scale = np.sqrt(stats.chi2.ppf((level + 1) / 2, df) / df)[:, None, None]
    shared = np.sqrt(sizes / (sizes + control_size))
    unique = np.sqrt(1 - shared**2)
    shift = shared * z[None, :, None]
    inside = stats.norm.cdf((statistic * scale + shift) / unique)
    if alternative == "two-sided":
        inside = inside - stats.norm.cdf((-statistic * scale + shift) / unique)
    all_inside = np.prod(inside, axis=2)
    return 1 - (level_weights / 2) @ all_inside @ (z_weights / z_weights.sum())


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
@pytest.mark.parametrize("seed", range(6))
def test_dunnett_matches_the_exact_distribution(seed, alternative):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(4, 12, size=int(rng.integers(3, 6)))
    samples = [rng.normal(rng.normal(), size=size) for size in sizes]

    actual = sp.posthoc_dunnett(samples, control=1, alternative=alternative)

    df = sizes.sum() - len(sizes)
    variance = sum(size * sample.var() for size, sample in zip(sizes, samples)) / df
    for group in range(1, len(sizes)):
        difference = samples[group].mean() - samples[0].mean()
        statistic = difference / math.sqrt(variance * (1 / sizes[group] + 1 / sizes[0]))
        statistic = {"two-sided": abs(statistic), "greater": statistic, "less": -statistic}[
            alternative
        ]
        expected = dunnett_sf(statistic, sizes[0], sizes[1:], df, alternative)
        assert actual.loc[1, group + 1] == pytest.approx(expected, abs=1e-3)


def anderson_darling(samples, midrank):
    """Scholz and Stephens (1987), equations 3 (right-continuous) and 7 (midrank)."""
    pooled = np.sort(np.concatenate(samples))
    total = len(pooled)
    values, counts = np.unique(pooled, return_counts=True)
    below = np.array([(pooled < value).sum() for value in values])
    position = below + counts / 2 if midrank else below + counts
    spread = position * (total - position) - (total * counts / 4 if midrank else 0)
    kept = slice(None) if midrank else slice(None, -1)
    statistic = 0
    for sample in samples:
        inside = np.array([(sample == value).sum() for value in values])
        reached = np.array([(sample < value).sum() for value in values])
        reached = reached + (inside / 2 if midrank else inside)
        gaps = (total * reached - len(sample) * position) ** 2
        statistic += np.sum((counts * gaps)[kept] / spread[kept]) / len(sample)
    return statistic


@pytest.mark.parametrize("midrank", [True, False])
@pytest.mark.parametrize("seed", range(8))
def test_anderson_matches_every_split_of_the_pooled_sample(seed, midrank):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(3, 6, size=3)
    samples = [rng.normal(size=size) for size in sizes]
    if seed % 2:
        samples = [np.append(rng.integers(0, 5, size=size - 1), 5 + size) for size in sizes]

    actual = sp.posthoc_anderson(samples, midrank=midrank).to_numpy()

    for first, second in itertools.combinations(range(3), 2):
        pooled = np.concatenate([samples[first], samples[second]])
        null = []
        for chosen in itertools.combinations(range(len(pooled)), sizes[first]):
            mask = np.isin(np.arange(len(pooled)), chosen)
            null.append(anderson_darling([pooled[mask], pooled[~mask]], midrank))
        observed = anderson_darling([samples[first], samples[second]], midrank)
        expected = np.mean(np.array(null) >= observed - 1e-9)
        assert actual[first, second] == pytest.approx(expected, abs=1e-12)


def use_every_permutation(monkeypatch, size):
    """Make resampling visit all orders once, which turns the simulation into an exact test."""
    orders = itertools.permutations(range(size))
    monkeypatch.setattr(np.random, "permutation", lambda values: values[list(next(orders))])
    return math.factorial(size)


def split(values, sizes):
    stops = list(itertools.accumulate(sizes))
    return [values[stop - size : stop] for stop, size in zip(stops, sizes)]


def signed_square(value):
    return abs(value) * value


def midranks(values):
    return [
        Fraction(2 * sum(v < value for v in values) + sum(v == value for v in values) + 1, 2)
        for value in values
    ]


def npm_statistics(values, sizes):
    """Squares keep the statistics rational, so equal ones compare as equal."""
    means = [sum(ranks) / len(ranks) for ranks in split(midranks(values), sizes)]
    return {
        (first, last): max(
            signed_square(means[last] - means[middle])
            / (Fraction(1, sizes[last]) + Fraction(1, sizes[middle]))
            for middle in range(first, last)
        )
        for first, last in itertools.combinations(range(len(sizes)), 2)
    }


RANK_DESIGNS = [
    ((2, 1, 2), [3, 1, 2, 5, 4]),
    ((1, 2, 2), [1, 4, 2, 3, 5]),
    ((2, 2, 1), [2, 1, 4, 3, 5]),
    ((1, 1, 1, 2), [2, 1, 4, 3, 5]),
    ((1, 2, 3), [1, 3, 2, 4, 6, 5]),
    ((3, 1, 2), [2, 1, 4, 3, 6, 5]),
]


@pytest.mark.parametrize("alternative", ["greater", "less"])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize(("sizes", "values"), RANK_DESIGNS)
def test_npm_matches_every_permutation(monkeypatch, sizes, values, tied, alternative):
    values = [(value + 1) // 2 for value in values] if tied else values
    count = use_every_permutation(monkeypatch, len(values))
    samples = [np.array(sample, dtype=float) for sample in split(values, sizes)]

    actual = sp.posthoc_npm_test(samples, alternative=alternative, nperm=count).to_numpy()

    sign = 1 if alternative == "greater" else -1
    observed = npm_statistics([sign * value for value in values], sizes)
    null = [
        npm_statistics([sign * value for value in order], sizes)
        for order in itertools.permutations(values)
    ]
    for pair, statistic in observed.items():
        exceedances = sum(permuted[pair] >= statistic for permuted in null)
        assert actual[pair] == pytest.approx((exceedances + 1) / (count + 1), abs=1e-12)


def umbrella_counts(values, sizes):
    groups = split(values, sizes)
    ordered = {
        (low, high): sum(x < y for x in groups[low] for y in groups[high])
        for low, high in itertools.permutations(range(len(sizes)), 2)
    }
    return [
        sum(
            count
            for (low, high), count in ordered.items()
            if low < high <= peak or low > high >= peak
        )
        for peak in range(len(sizes))
    ]


@pytest.mark.parametrize(("sizes", "values"), RANK_DESIGNS)
def test_mackwolfe_unknown_peak_matches_every_permutation(monkeypatch, sizes, values):
    null = [umbrella_counts(order, sizes) for order in itertools.permutations(values)]
    moments = []
    for counts in zip(*null):
        mean = Fraction(sum(counts), len(counts))
        moments.append((mean, sum((count - mean) ** 2 for count in counts) / len(counts)))

    def statistic(counts):
        return max(
            signed_square(count - mean) / variance
            for count, (mean, variance) in zip(counts, moments)
        )

    observed = statistic(umbrella_counts(values, sizes))
    exceedances = sum(statistic(counts) >= observed for counts in null)
    count = use_every_permutation(monkeypatch, len(values))

    p_value, actual = sp.test_mackwolfe(split(values, sizes), n_perm=count)

    assert signed_square(actual) == pytest.approx(float(observed), abs=1e-12)
    assert p_value == pytest.approx((exceedances + 1) / (count + 1), abs=1e-12)


def samples_with_ordered_range(statistic, sizes):
    """Unit pooled variance and equal means, except for a larger last one."""
    residuals = [np.arange(size) - (size - 1) / 2 for size in sizes]
    df = sum(sizes) - len(sizes)
    scale = math.sqrt(df / sum(np.sum(residual**2) for residual in residuals))
    last = statistic * math.sqrt((1 / max(sizes[:-1]) + 1 / sizes[-1]) / 2)
    means = [0] * (len(sizes) - 1) + [last]
    return [mean + scale * residual for mean, residual in zip(means, residuals)]


def check_ordered_range(statistic, sizes, expected, **tolerance):
    p_value, actual, df = sp.test_osrt(samples_with_ordered_range(statistic, sizes))
    assert actual == pytest.approx(statistic)
    assert df == sum(sizes) - len(sizes)
    assert p_value == pytest.approx(expected, **tolerance)


@pytest.mark.parametrize(
    ("k", "size", "critical_value"),
    [
        (5, 2, 5.000),
        (5, 3, 4.180),
        (3, 6, 3.206),
        (4, 6, 3.548),
        (5, 5, 3.840),
        (3, 11, 3.070),
        (6, 6, 3.948),
        (8, 6, 4.197),
    ],
)
def test_osrt_reproduces_the_published_critical_values(k, size, critical_value):
    check_ordered_range(critical_value, [size] * k, 0.05, abs=3e-4)


def integrate_over_sigma(conditional_sf, df):
    """Integrate over the pooled standard deviation on a log scale, which keeps tiny tails."""
    nodes, weights = np.polynomial.legendre.leggauss(60)
    low, high = np.log(stats.chi2.ppf([1e-14, 1 - 1e-14], df)) / 2
    log_chi = (high - low) / 2 * nodes + (high + low) / 2
    chi = np.exp(log_chi)
    density = weights * (high - low) / 2 * chi * stats.chi.pdf(chi, df)
    sigmas = chi / math.sqrt(df)
    return sum(weight * conditional_sf(sigma) for weight, sigma in zip(density, sigmas))


def equal_sizes_ordered_range_sf(statistic, k, df):
    """Follow the smallest mean so far, whose range is first reached by each new mean."""
    z, step = np.linspace(-9, 9, 1201, retstep=True)
    density = stats.norm.pdf(z)

    def conditional_sf(sigma):
        smallest, reached = density, 0
        reach = stats.norm.sf(z + statistic * sigma)
        above = stats.norm.sf(z) - reach
        for _ in range(k - 1):
            reached += np.sum(smallest * reach) * step
            higher = (np.cumsum(smallest[::-1])[::-1] - smallest / 2) * step
            smallest = density * higher + smallest * above
        return reached

    return integrate_over_sigma(conditional_sf, df)


@pytest.mark.parametrize("statistic", [1.5, 4, 8, 14])
@pytest.mark.parametrize(("k", "size"), [(3, 3), (4, 8), (6, 2), (9, 4)])
def test_osrt_matches_the_exact_distribution_for_equal_sizes(k, size, statistic):
    expected = equal_sizes_ordered_range_sf(statistic, k, k * (size - 1))
    check_ordered_range(statistic, [size] * k, expected, rel=5e-3)


def three_groups_ordered_range_sf(statistic, sizes, df):
    z, step = np.linspace(-9, 9, 301, retstep=True)
    density = stats.norm.pdf(z) * step
    nodes, weights = np.polynomial.legendre.leggauss(100)
    roots = np.sqrt(sizes)
    first = z / roots[0]

    def conditional_sf(sigma):
        def limit(i, j):
            return statistic * sigma * math.sqrt((1 / sizes[i] + 1 / sizes[j]) / 2)

        second_limit = (first + limit(0, 1)) * roots[1]
        half_width = (np.clip(second_limit, -9, 9) + 9) / 2
        second = half_width[:, None] * (nodes + 1) - 9
        third_limit = np.minimum(first[:, None] + limit(0, 2), second / roots[1] + limit(1, 2))
        third = (stats.norm.pdf(second) * stats.norm.sf(third_limit * roots[2])) @ weights
        return np.sum(density * (stats.norm.sf(second_limit) + half_width * third))

    return integrate_over_sigma(conditional_sf, df)


@pytest.mark.parametrize("statistic", [1.5, 4, 8, 14])
@pytest.mark.parametrize("sizes", [(3, 9, 5), (2, 30, 4), (25, 3, 3), (4, 4, 40), (2, 1, 3)])
def test_osrt_matches_the_exact_distribution_for_unequal_sizes(sizes, statistic):
    expected = three_groups_ordered_range_sf(statistic, sizes, sum(sizes) - 3)
    check_ordered_range(statistic, sizes, expected, rel=5e-3)


@pytest.mark.parametrize("alternative", ["greater", "less"])
def test_osrt_of_two_groups_is_the_one_sided_t_test(alternative):
    first, second = [1.0, 4.0, 2.0], [3.0, 5.0, 9.0, 4.0, 6.0]

    actual = sp.test_osrt([first, second], alternative=alternative)[0]

    expected = stats.ttest_ind(second, first, alternative=alternative).pvalue
    assert actual == pytest.approx(expected, rel=1e-12)


def test_osrt_is_deterministic_and_leaves_the_random_state_alone():
    samples = samples_with_ordered_range(3.5, (4, 7, 5, 9))
    state = np.random.get_state()[1].copy()

    assert sp.test_osrt(samples) == sp.test_osrt(samples)

    np.testing.assert_array_equal(np.random.get_state()[1], state)
