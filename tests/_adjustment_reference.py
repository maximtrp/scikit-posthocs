"""Textbook definitions of adjusted p-values, written independently of the package."""

from decimal import Decimal, localcontext

import numpy as np

ALPHA = 0.05


def _sidak(p, exponent):
    with localcontext() as ctx:
        ctx.prec = 400
        return float(1 - (1 - Decimal(float(p))) ** exponent)


def _simes(p):
    return min(len(p) * value / rank for rank, value in enumerate(sorted(p), 1))


def _hommel(p, i):
    # Closed testing: the least significant subset of each size holding p[i]
    # consists of p[i] and the largest remaining p-values.
    others = p[:i] + p[i + 1 :]
    return max(_simes([p[i], *others[len(others) - size :]]) for size in range(len(p)))


def _bh(p, i):
    return min(1.0, min(len(p) * p[j] / (j + 1) for j in range(i, len(p))))


def _two_stage(p, i, alpha):
    m = len(p)
    rejected = max((j + 1 for j in range(m) if p[j] <= (j + 1) / m * alpha), default=0)
    nulls = m - rejected if rejected < m else m
    return _bh(p, i) * nulls / m


DEFINITIONS = {
    "bonferroni": lambda p, i: len(p) * p[i],
    "sidak": lambda p, i: _sidak(p[i], len(p)),
    "holm": lambda p, i: max((len(p) - j) * p[j] for j in range(i + 1)),
    "holm-sidak": lambda p, i: max(_sidak(p[j], len(p) - j) for j in range(i + 1)),
    "simes-hochberg": lambda p, i: min((len(p) - j) * p[j] for j in range(i, len(p))),
    "hommel": _hommel,
    "fdr_bh": _bh,
    "fdr_by": lambda p, i: (
        min(len(p) * p[j] / (j + 1) for j in range(i, len(p)))
        * sum(1 / rank for rank in range(1, len(p) + 1))
    ),
    "fdr_tsbh": lambda p, i: _two_stage(p, i, ALPHA),
    "fdr_tsbky": lambda p, i: _two_stage(p, i, ALPHA / (1 + ALPHA)) * (1 + ALPHA),
    "fdr_gbs": lambda p, i: max(
        (len(p) - j) / (j + 1) * p[j] / (1 - p[j]) if p[j] < 1 else np.inf for j in range(i + 1)
    ),
}


def reference_adjustment(p_values, method):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values, kind="stable")
    ordered = p_values[order].tolist()
    adjusted = np.empty(len(ordered))
    for rank, position in enumerate(order):
        adjusted[position] = min(1.0, DEFINITIONS[method](ordered, rank))
    return adjusted
