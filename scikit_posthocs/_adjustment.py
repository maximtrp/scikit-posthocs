import numpy as np

_TWO_STAGE_ALPHA = 0.05


def _step_down_factors(p: np.ndarray) -> np.ndarray:
    return np.arange(p.size, 0, -1)


def _running_min_from_largest(values: np.ndarray) -> np.ndarray:
    return np.minimum.accumulate(values[::-1])[::-1]


def _bonferroni(p: np.ndarray) -> np.ndarray:
    return p * p.size


def _sidak(p: np.ndarray) -> np.ndarray:
    return -np.expm1(p.size * np.log1p(-p))


def _holm(p: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(p * _step_down_factors(p))


def _holm_sidak(p: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(-np.expm1(_step_down_factors(p) * np.log1p(-p)))


def _simes_hochberg(p: np.ndarray) -> np.ndarray:
    return _running_min_from_largest(p * _step_down_factors(p))


def _hommel(p: np.ndarray) -> np.ndarray:
    # Wright (1992), Adjusted p-values for simultaneous inference, appendix.
    adjusted = p.copy()
    for m in range(p.size, 1, -1):
        simes = np.min(m * p[-m:] / np.arange(1, m + 1))
        adjusted[-m:] = np.maximum(adjusted[-m:], simes)
        adjusted[:-m] = np.maximum(adjusted[:-m], np.minimum(m * p[:-m], simes))
    return adjusted


def _fdr_bh(p: np.ndarray) -> np.ndarray:
    ranks = np.arange(1, p.size + 1)
    return np.minimum(_running_min_from_largest(p * p.size / ranks), 1.0)


def _fdr_by(p: np.ndarray) -> np.ndarray:
    ranks = np.arange(1, p.size + 1)
    return _running_min_from_largest(p * p.size * np.sum(1.0 / ranks) / ranks)


def _two_stage(p: np.ndarray, first_stage_alpha: float) -> np.ndarray:
    thresholds = np.arange(1, p.size + 1) / p.size * first_stage_alpha
    below = np.flatnonzero(p <= thresholds)
    rejected = below[-1] + 1 if below.size else 0
    # Rejecting nothing or everything leaves no null proportion to estimate.
    null_share = 1.0 if rejected == p.size else (p.size - rejected) / p.size
    return _fdr_bh(p) * null_share


def _fdr_tsbh(p: np.ndarray) -> np.ndarray:
    return _two_stage(p, _TWO_STAGE_ALPHA)


def _fdr_tsbky(p: np.ndarray) -> np.ndarray:
    inflation = 1.0 + _TWO_STAGE_ALPHA
    return _two_stage(p, _TWO_STAGE_ALPHA / inflation) * inflation


def _fdr_gbs(p: np.ndarray) -> np.ndarray:
    ranks = np.arange(1, p.size + 1)
    return np.maximum.accumulate((p.size + 1.0 - ranks) / ranks * p / (1.0 - p))


_METHODS = {
    **dict.fromkeys(("bonferroni", "bonf", "b"), _bonferroni),
    **dict.fromkeys(("sidak", "s"), _sidak),
    **dict.fromkeys(("holm", "h"), _holm),
    **dict.fromkeys(("holm-sidak", "hs"), _holm_sidak),
    **dict.fromkeys(("simes-hochberg", "sh"), _simes_hochberg),
    **dict.fromkeys(("hommel", "ho"), _hommel),
    **dict.fromkeys(("fdr_bh", "fdr_i", "fdr_p", "fdri", "fdrp"), _fdr_bh),
    **dict.fromkeys(("fdr_by", "fdr_n", "fdr_c", "fdrn", "fdrcorr"), _fdr_by),
    **dict.fromkeys(("fdr_tsbh", "fdr_2sbh"), _fdr_tsbh),
    **dict.fromkeys(("fdr_tsbky", "fdr_2sbky", "fdr_twostage"), _fdr_tsbky),
    "fdr_gbs": _fdr_gbs,
}


def adjust_pvalues(p_values: np.ndarray, method: str) -> np.ndarray:
    """Adjust p-values for multiple comparisons, keeping their order."""
    adjust = _METHODS.get(method.lower())
    if adjust is None:
        raise ValueError(f"p_adjust method {method!r} is not recognized")
    p = np.asarray(p_values, dtype=float)
    # Undefined p-values are not tests, so they neither count nor affect the others.
    defined = np.flatnonzero(~np.isnan(p))
    order = defined[np.argsort(p[defined])]
    adjusted = np.full_like(p, np.nan)
    # A p-value of one gives log(0) or 1 / 0, whose infinite limits are correct.
    with np.errstate(divide="ignore"):
        adjusted[order] = np.minimum(adjust(p[order]), 1.0)
    return adjusted
