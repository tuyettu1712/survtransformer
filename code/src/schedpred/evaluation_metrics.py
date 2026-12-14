"""Metrics of the evaluation (module: evaluation). Pure functions: arrays in, numbers out.

Time is counted in days from the forecast origin (2025-10-31, end of day); the follow-up ends at
day 365 (2026-10-31), a visit on that day is observed. Hazards are counted in days since the last
visit, so a customer who already waited ``d0`` days is at day ``d0`` at the origin.
Every function accepts customer weights (the sampling weight of each customer); equal weights give
the plain, unweighted metric.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd

from schedpred.evaluation import CENSORING_MIN_G, HAZARD_DAYS

LAST_HAZARD_DAY = HAZARD_DAYS - 1  # 730: day 731 is the "later than two years" bin and is not resolved
FOLLOW_UP_DAYS = 365


def cumulative_probability(hazards: np.ndarray, days_waited: np.ndarray, t) -> tuple:
    """Probability of a visit within ``t`` days of the origin, from the daily hazards.

    P = 1 - S(d0 + t) / S(d0), where S(d) is the chance of no visit up to day d (since the last visit).
    Input: hazards (n, 731); days_waited d0 (n,); t one number or an array of m numbers.
    Output: (prob, clamped, beyond). prob has shape (n,) or (n, m). clamped is True where d0 + t is
    past day 730 (the probability is then computed to day 730, a lower bound); beyond is True where
    d0 >= 731 (prob is NaN: these customers are reported as a separate group).
    Example: hazard 0.01 every day, d0 = 10, t = 30: 1 - 0.99^30 = 0.26.
    """
    hazards = np.asarray(hazards, dtype=float)
    d0 = np.asarray(days_waited).astype(int)
    scalar = np.ndim(t) == 0
    t_arr = np.atleast_1d(np.asarray(t)).astype(int)
    survival = np.concatenate([np.ones((len(hazards), 1)), np.cumprod(1.0 - hazards, axis=1)], axis=1)
    beyond = d0 > LAST_HAZARD_DAY
    d0c = np.minimum(d0, LAST_HAZARD_DAY)
    end = np.minimum(d0[:, None] + t_arr[None, :], LAST_HAZARD_DAY)
    clamped = (d0[:, None] + t_arr[None, :] > LAST_HAZARD_DAY) & ~beyond[:, None]
    rows = np.arange(len(hazards))
    s0 = survival[rows, d0c][:, None]
    s1 = np.take_along_axis(survival, end, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        prob = np.where(s0 > 0, 1.0 - s1 / s0, 1.0)
    prob[beyond] = np.nan
    if scalar:
        return prob[:, 0], clamped[:, 0], beyond
    return prob, clamped, beyond


def censoring_survival(time: np.ndarray, event: np.ndarray, weight: np.ndarray | None = None,
                       admin_time: int = FOLLOW_UP_DAYS, floor: float = CENSORING_MIN_G) -> np.ndarray:
    """Kaplan-Meier estimate G(t) of the chance of still being uncensored at day t, for t = 0..admin_time.

    A customer is censored when event is 0 and time is before ``admin_time``. Ending at
    ``admin_time`` (the last day of the data) is administrative: the customer counts as observed
    at that day, so it is not a censoring. G is floored at ``floor`` so inverse weights stay bounded.
    Input: time (days from the origin), event (1 = visit seen), weights. Output: array of length admin_time + 1.
    Example: nobody censored before day 365 gives G = 1 for every day.
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(int)
    w = np.ones(len(time)) if weight is None else np.asarray(weight, dtype=float)
    censored = (event == 0) & (time < admin_time)
    g = np.ones(admin_time + 1)
    if censored.any():
        for c in np.unique(time[censored]):
            at_risk = w[time >= c].sum()
            died = w[censored & (time == c)].sum()
            g[int(math.ceil(c)):] *= 1.0 - died / at_risk
    return np.maximum(g, floor)


def time_dependent_auc(score, case, control, weight=None) -> float:
    """Weighted AUC: chance that a case scores above a control (ties count one half).

    Input: scores; case and control boolean flags (customers that are neither are ignored); weights.
    Output: AUC, or NaN when there is no case or no control.
    Example: cases 0.8 and 0.6, controls 0.7, 0.3, 0.2: 5 of 6 pairs are won, AUC = 0.833.
    """
    score = np.asarray(score, dtype=float)
    case, control = np.asarray(case, bool), np.asarray(control, bool)
    w = np.ones(len(score)) if weight is None else np.asarray(weight, dtype=float)
    ok = ~np.isnan(score)
    case, control = case & ok, control & ok
    if not case.any() or not control.any():
        return float("nan")
    values, inverse = np.unique(score[case | control], return_inverse=True)
    case_w = np.bincount(inverse, weights=(w * case)[case | control], minlength=len(values))
    ctrl_w = np.bincount(inverse, weights=(w * control)[case | control], minlength=len(values))
    below = np.cumsum(ctrl_w) - ctrl_w
    return float((case_w * (below + 0.5 * ctrl_w)).sum() / (case_w.sum() * ctrl_w.sum()))


def brier_ipcw(prob, time, event, g, t: int, weight=None) -> float:
    """Brier score at day ``t`` with inverse-probability-of-censoring weights.

    Customers with a visit by t count (1 - p)^2 / G(time); customers still without a visit after t
    count p^2 / G(t); customers censored before t drop out (their share is carried by the weights).
    Input: prob (chance of a visit by t), time and event (follow-up from the origin), g (array
    G(0..365)), t, weights. Output: weighted mean score (lower is better).
    Example: visit on day 40, p = 0.7, G = 1: (1 - 0.7)^2 = 0.09.
    """
    prob, time = np.asarray(prob, float), np.asarray(time, float)
    event = np.asarray(event).astype(int)
    w = np.ones(len(prob)) if weight is None else np.asarray(weight, float)
    had = (event == 1) & (time <= t)
    still = (time > t) | ((event == 0) & (time >= t))  # a customer seen without a visit through day t
    ok = ~np.isnan(prob)
    gi = g[np.minimum(np.ceil(time).astype(int), len(g) - 1)]
    loss = np.where(had, (1 - prob) ** 2 / gi, np.where(still, prob ** 2 / g[t], 0.0))
    loss = np.where(ok, loss, 0.0)
    return float((w * loss)[ok].sum() / w[ok].sum())


def integrated_brier(prob_grid, grid_days, time, event, g, weight=None) -> float:
    """Brier score averaged over a grid of days from 1 to 365 (trapezoid rule, divided by the span).

    Input: prob_grid (n, m) chance of a visit by each grid day; grid_days (m,) increasing; the rest as
    ``brier_ipcw``. Output: one number. Example: a score that is 0.1 on every day gives 0.1.
    """
    grid_days = np.asarray(grid_days).astype(int)
    scores = np.array([brier_ipcw(prob_grid[:, j], time, event, g, int(d), weight) for j, d in enumerate(grid_days)])
    if len(grid_days) == 1:
        return float(scores[0])
    return float(np.trapezoid(scores, grid_days) / (grid_days[-1] - grid_days[0]))


def chain_step_errors(predicted_day, true_day, censor_day: int = FOLLOW_UP_DAYS, weight=None) -> dict:
    """Error in days between the predicted and the true date of one chained visit, for every customer.

    Main number (``mae_censored``): |min(pred, C) - min(true, C)| over ALL customers, with C the last observed day. A true
    visit that never happened in the data counts as C; a customer with no predicted day (no median inside two years) counts
    as predicted at C, so every model is scored on the same customers (nobody is dropped). Also: ``mae_observed`` (customers
    whose true visit is observed, the same rule for a missing prediction), the share of customers whose true visit is
    censored, the share of predictions inside the window when the true visit is censored, and the number of customers
    with no predicted day (reported, never dropped).
    Input: predicted and true days from the origin (NaN = none), weights. Output: dict.
    Example: predicted 45, true 38: error 7. No predicted day and true visit at day 100: |365 - 100| = 265.
    """
    p, tr = np.asarray(predicted_day, float), np.asarray(true_day, float)
    w = np.ones(len(p)) if weight is None else np.asarray(weight, float)
    has_pred = ~np.isnan(p)
    pred_c = np.where(has_pred, np.minimum(p, censor_day), censor_day)
    true_c = np.where(np.isnan(tr), censor_day, np.minimum(tr, censor_day))
    err = np.abs(pred_c - true_c)
    everyone = np.ones(len(p), bool)
    observed = ~np.isnan(tr) & (tr <= censor_day)
    cens = ~observed
    return {
        "n_customers": int(len(p)), "n_without_prediction": int((~has_pred).sum()),
        "mae_censored": _wmean(err, w, everyone),
        "mae_observed": _wmean(err, w, observed),
        "share_true_censored": float(w[cens].sum() / w.sum()) if len(w) else float("nan"),
        "share_pred_inside_when_censored": _wmean((has_pred & (p <= censor_day)).astype(float), w, cens),
    }


def _wmean(x, w, mask) -> float:
    return float((x[mask] * w[mask]).sum() / w[mask].sum()) if mask.any() and w[mask].sum() > 0 else float("nan")


def precision_recall_f1(pred_sets, true_sets, weight=None) -> dict:
    """Micro and macro precision, recall and F1 of predicted against true sets of diseases (one set per visit).

    Micro pools the counts of all visits and labels; macro scores each label and averages over the
    labels that appear in a prediction or in the truth. Counts are weighted by the visit weight.
    Example: predicted {flu, hepatitis B}, true {flu}: one hit, one false alarm: precision 0.5, recall 1.0.
    """
    w = np.ones(len(pred_sets)) if weight is None else np.asarray(weight, float)
    tp, fp, fn = Counter(), Counter(), Counter()
    for ps, ts, wi in zip(pred_sets, true_sets, w):
        ps, ts = set(ps or ()), set(ts or ())
        for lab in ps & ts:
            tp[lab] += wi
        for lab in ps - ts:
            fp[lab] += wi
        for lab in ts - ps:
            fn[lab] += wi
    # Sum over the labels in sorted order: the order of a set changes from one Python process to the next,
    # and a different order of float additions can change the last digit of the result.
    labels = sorted(set(tp) | set(fp) | set(fn))
    out = {}
    out["micro_precision"], out["micro_recall"], out["micro_f1"] = _prf(
        sum(tp[l] for l in labels), sum(fp[l] for l in labels), sum(fn[l] for l in labels))
    # a label with nothing predicted (or nothing true) scores 0 for the undefined part, as usual for macro averages
    rows = [tuple(0.0 if x != x else x for x in _prf(tp[l], fp[l], fn[l])) for l in labels]
    for k, name in enumerate(("macro_precision", "macro_recall", "macro_f1")):
        out[name] = float(np.mean([r[k] for r in rows])) if rows else float("nan")
    return out


def _prf(tp, fp, fn) -> tuple:
    p = tp / (tp + fp) if tp + fp > 0 else float("nan")
    r = tp / (tp + fn) if tp + fn > 0 else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and p + r > 0 else float("nan")
    return p, r, f


def exact_set_match(pred_sets, true_sets, weight=None) -> float:
    """Weighted share of visits whose predicted set equals the true set. Example: 1 of 2 visits: 0.5."""
    w = np.ones(len(pred_sets)) if weight is None else np.asarray(weight, float)
    same = np.array([set(p or ()) == set(t or ()) for p, t in zip(pred_sets, true_sets)], dtype=float)
    return float((same * w).sum() / w.sum()) if len(w) else float("nan")


def wape(actual, forecast) -> float:
    """Weighted absolute percentage error: sum |actual - forecast| / sum actual.

    Example: actual 100, 120, 80; forecast 90, 130, 100: 40 / 300 = 0.1333.
    """
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.abs(a - f).sum() / a.sum()) if a.sum() > 0 else float("nan")


def top_n_precision_recall(score, label, fraction: float, weight=None) -> dict:
    """Precision and recall among the top ``fraction`` of customers ranked by score (highest first).

    Input: scores, 0/1 labels (1 = the event to find, for the reminder ranking: no visit in w weeks),
    the share of customers called, weights. Output: dict with n_called, precision, recall.
    Example: 1,000 overdue customers, fraction 0.10: 100 calls.
    """
    score, label = np.asarray(score, float), np.asarray(label).astype(bool)
    w = np.ones(len(score)) if weight is None else np.asarray(weight, float)
    ok = ~np.isnan(score)
    score, label, w = score[ok], label[ok], w[ok]
    n_called = int(math.ceil(fraction * len(score)))
    top = np.argsort(-score, kind="stable")[:n_called]
    hits = w[top][label[top]].sum()
    return {"n_called": n_called, "precision": float(hits / w[top].sum()) if n_called else float("nan"),
            "recall": float(hits / w[label].sum()) if label.any() else float("nan")}


def visit_day_at_level(hazards: np.ndarray, days_waited: np.ndarray, level: float = 0.5) -> np.ndarray:
    """Day on which the chance of a visit first reaches ``level`` (alpha), counted from the day already waited.

    The predicted day of a step is the first day on which the cumulative return probability, given no visit up to the
    days already waited d0, reaches ``level``. Counted from the hazards of days d0 + 1 .. 730. NaN when it never reaches
    the level by day 730 ("no predicted visit within two years": the customer is NOT given day 731; the caller counts
    them at every step) or when d0 >= 731. ``level`` is at least 0.5 and at most 1; the
    default 0.5 is the median date.
    Input: hazards (n, 731), days_waited (n,), level. Output: array (n,) of days after d0 (>= 1).
    Example: hazard 0.1 every day, d0 = 0: 1 - 0.9^7 = 0.52 reaches 0.5 on day 7, 1 - 0.9^10 = 0.65 reaches 0.6 on day 9.
    """
    if not 0.5 <= level <= 1.0:
        raise ValueError(f"the visit day level must be between 0.5 and 1, not {level}")
    n = len(hazards)
    d0 = np.asarray(days_waited).astype(int)
    survival = np.concatenate([np.ones((n, 1)), np.cumprod(1.0 - np.asarray(hazards, float), axis=1)[:, :LAST_HAZARD_DAY]], axis=1)
    s0 = survival[np.arange(n), np.minimum(d0, LAST_HAZARD_DAY)][:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        prob = np.where(s0 > 0, 1.0 - survival / s0, 1.0)
    days = np.arange(LAST_HAZARD_DAY + 1)[None, :]
    reached = (prob >= level - 1e-12) & (days > d0[:, None])
    first = np.where(reached.any(axis=1), reached.argmax(axis=1), -1)
    out = np.where(first >= 0, first - d0, np.nan).astype(float)
    out[d0 > LAST_HAZARD_DAY] = np.nan
    return out


def median_visit_day(hazards: np.ndarray, days_waited: np.ndarray) -> np.ndarray:
    """The median date: ``visit_day_at_level`` with the level 0.5 (kept for the callers of the first version).

    Example: hazard 0.1 every day, d0 = 0: the median is day 7.
    """
    return visit_day_at_level(hazards, days_waited, 0.5)


# --- disease-level metrics (PR-AUC, ROC and calibration curves, C-index, log-loss) -------------------

def _weights(label, weight) -> np.ndarray:
    return np.ones(len(label)) if weight is None else np.asarray(weight, float)


def average_precision(score, label, weight=None) -> float:
    """PR-AUC: the area under the precision-recall curve (average precision), weighted by ``weight``.

    NaN when there is no positive label. Example: scores 0.9, 0.8, 0.1 with labels 1, 0, 1: precision 1 at recall 0.5, then
    0.67 at recall 1.0 gives 0.5 * 1.0 + 0.5 * 0.667 = 0.83 (the sklearn definition).
    """
    from sklearn.metrics import average_precision_score

    label = np.asarray(label).astype(int)
    if label.sum() == 0:
        return float("nan")
    return float(average_precision_score(label, np.asarray(score, float), sample_weight=_weights(label, weight)))


def roc_auc(score, label, weight=None) -> float:
    """Area under the ROC curve at disease level (every pair of one positive and one negative), weighted. NaN without both classes."""
    from sklearn.metrics import roc_auc_score

    label = np.asarray(label).astype(int)
    if label.sum() in (0, len(label)):
        return float("nan")
    return float(roc_auc_score(label, np.asarray(score, float), sample_weight=_weights(label, weight)))


def log_loss(prob, label, weight=None, eps: float = 1e-6) -> float:
    """Weighted binary log-loss; probabilities are kept between eps and 1 - eps. Example: prob 0.9 for label 1 and 0.2 for label 0
    give (-ln 0.9 - ln 0.8) / 2 = 0.164."""
    p = np.clip(np.asarray(prob, float), eps, 1 - eps)
    y = np.asarray(label).astype(float)
    w = _weights(y, weight)
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())


def calibration_table(prob, label, weight=None, n_bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Calibration curve and calibration error: ten equal-width probability bins.

    Output: (table bin_low, bin_high, n, weight, mean_predicted, observed_rate; the expected calibration error = the weighted mean
    of |mean_predicted - observed_rate| over the bins). Example: a model that says 0.3 for a group whose real rate is 0.2 has
    error 0.1 in that bin.
    """
    p, y = np.asarray(prob, float), np.asarray(label).astype(float)
    w = _weights(y, weight)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.minimum(np.digitize(p, edges[1:-1]), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = which == b
        if m.any() and w[m].sum() > 0:
            rows.append({"bin_low": edges[b], "bin_high": edges[b + 1], "n": int(m.sum()), "weight": float(w[m].sum()),
                         "mean_predicted": float(np.average(p[m], weights=w[m])), "observed_rate": float(np.average(y[m], weights=w[m]))})
    table = pd.DataFrame(rows, columns=["bin_low", "bin_high", "n", "weight", "mean_predicted", "observed_rate"])
    ece = float((table.weight * (table.mean_predicted - table.observed_rate).abs()).sum() / table.weight.sum()) if len(table) else float("nan")
    return table, ece


def curve_points(score, label, weight=None, kind: str = "roc", max_points: int = 200) -> pd.DataFrame:
    """The ROC curve (columns fpr, tpr, threshold) or the precision-recall curve (precision, recall, threshold), weighted, cut to at
    most ``max_points`` evenly spaced points so the file stays small."""
    from sklearn.metrics import precision_recall_curve, roc_curve

    label = np.asarray(label).astype(int)
    if label.sum() in (0, len(label)):
        return pd.DataFrame(columns=["fpr", "tpr", "threshold"] if kind == "roc" else ["precision", "recall", "threshold"])
    w = _weights(label, weight)
    if kind == "roc":
        a, b, t = roc_curve(label, np.asarray(score, float), sample_weight=w)
        out = pd.DataFrame({"fpr": a, "tpr": b, "threshold": t})
    else:
        a, b, t = precision_recall_curve(label, np.asarray(score, float), sample_weight=w)
        out = pd.DataFrame({"precision": a[:-1], "recall": b[:-1], "threshold": t})
    if len(out) > max_points:
        out = out.iloc[np.unique(np.linspace(0, len(out) - 1, max_points).astype(int))]
    return out.reset_index(drop=True)


def concordance_index(risk, time, event, weight=None) -> float:
    """Harrell's C-index: the share of comparable pairs in which the customer who returns first has the higher risk.

    A pair (i, j) is comparable when i has a visit (event 1) and time_i < time_j; it is concordant when risk_i > risk_j (half a
    point for equal risks). Pairs are weighted by weight_i * weight_j. NaN without a comparable pair. The pairs are counted in
    O(n log n) with a Fenwick tree over the ranks of the risks (customers are inserted from the latest time backwards, and every
    customer with a visit asks the tree for the weight of the later customers with a lower or equal risk), so 50,000 customers
    take about one second. Example: risks 0.9, 0.5, 0.1 for return times 10, 20, 30 (all events) give 1.0; reversed risks give 0.0.
    """
    r, t, e = np.asarray(risk, float), np.asarray(time, float), np.asarray(event).astype(bool)
    w = _weights(r, weight)
    n = len(r)
    if n == 0 or not e.any():
        return float("nan")
    rank = pd.factorize(r, sort=True)[0] + 1  # 1..m, equal risks share a rank
    m = int(rank.max())
    tree = [0.0] * (m + 1)

    def add(pos: int, value: float) -> None:
        while pos <= m:
            tree[pos] += value
            pos += pos & -pos

    def prefix(pos: int) -> float:
        out = 0.0
        while pos > 0:
            out += tree[pos]
            pos -= pos & -pos
        return out

    order = np.argsort(-t, kind="stable")  # latest time first
    num = den = inserted = 0.0
    k = 0
    while k < n:
        j = k
        while j < n and t[order[j]] == t[order[k]]:
            j += 1
        group = order[k:j]
        for i in group[e[group]]:  # customers with a visit ask about the strictly later customers
            lower, upto = prefix(rank[i] - 1), prefix(rank[i])
            num += w[i] * (lower + 0.5 * (upto - lower))
            den += w[i] * inserted
        for i in group:
            add(int(rank[i]), float(w[i]))
            inserted += float(w[i])
        k = j
    return num / den if den > 0 else float("nan")
