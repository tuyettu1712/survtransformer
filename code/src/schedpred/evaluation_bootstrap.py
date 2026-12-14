"""Paired bootstrap and group tables (module: evaluation).

The paired bootstrap resamples customers with replacement, inside each sampling stratum (strata_id)
so the sampling design is respected. The same resamples are used for every model, so the difference
between two models in one resample is a fair draw of that difference. The resamples are made from a
seed, one random generator per resample, so a run can be repeated exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd

from schedpred import config
from schedpred.evaluation import AUC_LOWER_BOUND_RULE, BOOTSTRAP_RESAMPLES

MIN_GROUP_SIZE = 30  # smaller groups are reported as "not enough customers" instead of a number


def bootstrap_indices(strata, n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = config.SEED) -> Iterator[np.ndarray]:
    """Yield ``n_resamples`` index arrays; each draws, inside every stratum, as many customers as it has.

    Input: a stratum label per customer (length n), number of resamples, seed.
    Output: generator of integer arrays of length n (positions of the chosen customers).
    Example: strata [a, a, b] can give [1, 1, 2]: customer 1 twice from stratum a, customer 2 from b.
    """
    codes = pd.factorize(pd.Series(np.asarray(strata)))[0]
    members = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    for r in range(n_resamples):
        rng = np.random.default_rng([seed, r])
        yield np.concatenate([rng.choice(m, size=len(m), replace=True) for m in members])


def paired_bootstrap(metric_fns: dict[str, Callable[[np.ndarray], float]], strata, n_resamples: int = BOOTSTRAP_RESAMPLES,
                     seed: int = config.SEED, reference: str | None = None) -> pd.DataFrame:
    """95% bootstrap intervals of each model's metric and of its difference from a reference model.

    Input: one function per model name, each taking an index array (positions of customers, repeats
    allowed) and returning the metric; stratum labels; resamples; seed; the reference model name
    (default: the first one). Output: DataFrame with columns name, kind ("model" or "difference to
    <reference>"), estimate (on all customers), ci_low, ci_high (2.5 and 97.5 percentiles), n_resamples.
    Example: models a and b, 1,000 resamples: rows a, b and "b - a" with their intervals.
    """
    names = list(metric_fns)
    reference = reference or names[0]
    n = len(np.asarray(strata))
    full = {m: metric_fns[m](np.arange(n)) for m in names}
    draws = {m: [] for m in names}
    for idx in bootstrap_indices(strata, n_resamples, seed):
        for m in names:
            draws[m].append(metric_fns[m](idx))
    rows = []
    for m in names:
        d = np.asarray(draws[m], float)
        rows.append((m, "model", full[m], *_interval(d), n_resamples))
    for m in names:
        if m == reference:
            continue
        d = np.asarray(draws[m], float) - np.asarray(draws[reference], float)
        rows.append((m, f"difference to {reference}", full[m] - full[reference], *_interval(d), n_resamples))
    return pd.DataFrame(rows, columns=["name", "kind", "estimate", "ci_low", "ci_high", "n_resamples"])


def _interval(draws: np.ndarray) -> tuple:
    ok = draws[~np.isnan(draws)]
    if len(ok) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))


def metrics_by_group(metric_fn: Callable[[np.ndarray], float], groups: pd.Series, min_size: int = MIN_GROUP_SIZE) -> pd.DataFrame:
    """The metric inside each group (for example age group), with the number of customers.

    Input: a function taking an index array, a Series of group labels (position = customer),
    the smallest group size. Output: DataFrame group, n_customers, value; value is NaN and ``note``
    says "not enough customers" below ``min_size``. Groups with no label are listed as "unknown".
    Example: groups ["0-1m", "0-1m", "2-4y"] with min_size 2: the "2-4y" row is NaN.
    """
    labels = pd.Series(np.asarray(groups)).fillna("unknown").astype(str)
    rows = []
    for g, idx in labels.groupby(labels).groups.items():
        pos = np.asarray(list(idx))
        enough = len(pos) >= min_size
        rows.append((g, len(pos), metric_fn(pos) if enough else float("nan"), "" if enough else "not enough customers"))
    return pd.DataFrame(rows, columns=["group", "n_customers", "value", "note"]).sort_values("group").reset_index(drop=True)


def reliable_horizon(lower_bounds: dict[int, float], threshold: float = AUC_LOWER_BOUND_RULE) -> int | None:
    """Longest horizon, counted from the shortest, whose AUC lower 95% bound stays at or above ``threshold``.

    Input: {horizon in days or months: lower bound}. Output: the horizon, or None when even the shortest fails.
    Example: {3: 0.82, 6: 0.74, 9: 0.69, 12: 0.75} gives 6 (9 fails, so 12 does not count).
    """
    last = None
    for h in sorted(lower_bounds):
        if not lower_bounds[h] >= threshold:
            break
        last = h
    return last
