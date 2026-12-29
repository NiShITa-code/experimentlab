"""Welch's one-way ANOVA and pairwise comparisons for independent groups."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

PostHoc = Literal["games-howell", "holm", "bonferroni"]


@dataclass(frozen=True)
class Comparison:
    """A signed difference (first minus second) and family-adjusted p-value."""

    first: str
    second: str
    difference: float
    p_value: float


@dataclass(frozen=True)
class WelchResult:
    """Omnibus test and pairwise comparisons in input order."""

    statistic: float
    df_num: int
    df_denom: float
    p_value: float
    posthoc: PostHoc
    comparisons: tuple[Comparison, ...]


def welch_anova(
    groups: Mapping[str, ArrayLike], *, posthoc: PostHoc = "games-howell"
) -> WelchResult:
    """Compare means of independent variants without assuming equal variances.

    Parameters
    ----------
    groups : mapping
        Each variant name maps to a one-dimensional sample with at least two
        finite observations and positive sample variance.
    posthoc : {"games-howell", "holm", "bonferroni"}
        Games-Howell uses the studentized range. The other options adjust
        two-sided pairwise Welch t-tests instead, not Games-Howell p-values.

    Returns
    -------
    WelchResult
        Welch F statistic, degrees of freedom, omnibus p-value and all
        pairwise comparisons, regardless of the omnibus result.
    """
    names = list(groups)
    k = len(names)
    if k < 2:
        raise ValueError("At least two variants are required")
    if posthoc not in ("games-howell", "holm", "bonferroni"):
        raise ValueError(f"Unknown post-hoc method: {posthoc}")

    means = np.empty(k)
    sizes = np.empty(k)
    variances = np.empty(k)
    for i, name in enumerate(names):
        x = np.asarray(groups[name], dtype=float)
        if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
            raise ValueError(f"{name}: expected at least two finite values in one dimension")
        means[i], sizes[i] = x.mean(), x.size
        variances[i] = x.var(ddof=1) / x.size
        if not np.isfinite(variances[i]) or variances[i] <= 0:
            raise ValueError(f"{name}: expected positive finite sample variance")

    # Welch (1951): inverse-variance weighted mean and corrected F ratio.
    weights = 1 / variances
    center = np.average(means, weights=weights)
    numerator = np.sum(weights * (means - center) ** 2) / (k - 1)
    correction = np.sum((1 - weights / weights.sum()) ** 2 / (sizes - 1)) / (k**2 - 1)
    statistic = numerator / (1 + 2 * (k - 2) * correction)
    df = 1 / (3 * correction)

    comparisons = _compare(names, means, sizes, variances, posthoc)
    return WelchResult(
        float(statistic),
        k - 1,
        float(df),
        float(stats.f.sf(statistic, k - 1, df)),
        posthoc,
        comparisons,
    )


def _compare(
    names: list[str],
    means: np.ndarray,
    sizes: np.ndarray,
    variances: np.ndarray,
    posthoc: PostHoc,
) -> tuple[Comparison, ...]:
    k = len(names)
    pairs = list(combinations(range(k), 2))
    left, right = np.array(pairs).T
    diff = means[left] - means[right]
    se2 = variances[left] + variances[right]
    t = np.abs(diff) / np.sqrt(se2)
    terms = variances**2 / (sizes - 1)
    pair_df = se2**2 / (terms[left] + terms[right])

    if posthoc == "games-howell":
        adjusted = stats.studentized_range.sf(np.sqrt(2) * t, k, pair_df)
    else:
        raw = 2 * stats.t.sf(t, pair_df)
        if posthoc == "bonferroni":
            adjusted = np.minimum(1, raw * len(pairs))
        else:
            # Holm: enforce monotonicity in sorted order, then restore pair order.
            order = np.argsort(raw)
            scaled = raw[order] * np.arange(len(pairs), 0, -1)
            adjusted = np.empty_like(raw)
            adjusted[order] = np.minimum(1, np.maximum.accumulate(scaled))

    return tuple(
        Comparison(names[i], names[j], float(delta), float(p))
        for (i, j), delta, p in zip(pairs, diff, adjusted, strict=True)
    )
