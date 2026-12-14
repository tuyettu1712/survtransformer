"""Shared evaluation of next-visit predictions (data contract, part 5).

This is the main file of the evaluation module. It first defines the one object every model
hands to the evaluation, ``NextVisitPrediction``: the 731 daily hazards of the next visit and the
probability of each candidate dose, for a set of customers at one forecast origin. Models
(hazard model, Transformer, baselines) build it from their ``predict_next`` output; the chaining
driver and the metrics read it. Other files of the module: evaluation_metrics.py,
evaluation_bootstrap.py, evaluation_truth.py, evaluation_chain.py and evaluation_synth.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Settings of the evaluation (kept in this module, next to the code that uses them).
HAZARD_DAYS = 731  # hazard_001 .. hazard_731; day 731 is the open-ended "later than two years" bin
AUC_CUTOFFS_DAYS = (30, 90, 180, 270, 365)  # days from the origin; 270 is the 9-month horizon
BOOTSTRAP_RESAMPLES = 1_000
MONTE_CARLO_RUNS_PILOT = 20
MONTE_CARLO_RUNS_MAIN = 50
CHAIN_STEPS_EVAL = 3  # chain steps used for chain-step error and dose sets
CHAIN_STEPS_DEMAND_MAX = 12  # cap on chained visits per customer when chaining demand to the horizon end
CENSORING_MIN_G = 0.05  # floor of the censoring survival G(t), so inverse weights stay bounded
REMINDER_WEEKS = (1, 2, 4)  # "no visit within w weeks" for the reminder ranking
REMINDER_TOP_FRACTIONS = (0.05, 0.10, 0.20)  # top-N as a share of the overdue customers
HORIZON_END = pd.Timestamp("2026-10-31")  # last observed day; time t = 365 days after the origin
AUC_LOWER_BOUND_RULE = 0.70  # a horizon is reliable while the lower 95% bound of the AUC stays at or above this
DOSE_PROB_COLUMNS = ("customer_id", "candidate_id", "disease", "prob")


@dataclass(frozen=True)
class NextVisitPrediction:
    """Prediction of the next visit for n customers at one forecast origin.

    Fields
    - customer_ids: array of n customer ids (strings), unique.
    - hazards: float array of shape (n, 731). Row i, column j-1 is the probability that customer i
      has a visit on day j since the last visit, given no visit before day j (clause 5.2).
      Day 731 is the "later than two years" bin.
    - dose_probs: DataFrame with columns customer_id, candidate_id, disease, prob: the probability
      that each candidate dose (one row per disease of the dose) is given at that visit
      (clause 5.3). Every customer_id must appear in customer_ids; a customer may have no rows.

    Example: three customers, hazard 0.01 on every day::

        pred = NextVisitPrediction(
            customer_ids=np.array(["c1", "c2", "c3"]),
            hazards=np.full((3, 731), 0.01),
            dose_probs=pd.DataFrame({"customer_id": ["c1"], "candidate_id": ["d1"],
                                     "disease": ["flu"], "prob": [0.7]}),
        )
    """

    customer_ids: np.ndarray
    hazards: np.ndarray
    dose_probs: pd.DataFrame

    def __post_init__(self) -> None:
        ids = np.asarray(self.customer_ids)
        haz = np.asarray(self.hazards, dtype=float)
        if ids.ndim != 1:
            raise ValueError("customer_ids must be one-dimensional")
        if len(set(ids.tolist())) != len(ids):
            raise ValueError("customer_ids must be unique")
        if haz.shape != (len(ids), HAZARD_DAYS):
            raise ValueError(f"hazards must have shape ({len(ids)}, {HAZARD_DAYS}), got {haz.shape}")
        if np.isnan(haz).any() or haz.min() < 0.0 or haz.max() > 1.0:
            raise ValueError("hazards must be probabilities between 0 and 1 without missing values")
        probs = self.dose_probs
        missing = [c for c in DOSE_PROB_COLUMNS if c not in probs.columns]
        if missing:
            raise ValueError(f"dose_probs lacks columns: {missing}")
        if len(probs) and (probs["prob"].isna().any() or probs["prob"].min() < 0 or probs["prob"].max() > 1):
            raise ValueError("dose_probs.prob must be probabilities between 0 and 1")
        unknown = set(probs["customer_id"]) - set(ids.tolist())
        if unknown:
            raise ValueError(f"dose_probs has customers that are not in customer_ids, for example {sorted(unknown)[:3]}")
        object.__setattr__(self, "customer_ids", ids)
        object.__setattr__(self, "hazards", haz)

    @property
    def n_customers(self) -> int:
        """Number of customers. Example: 3 for the object above."""
        return len(self.customer_ids)

    def survival(self) -> np.ndarray:
        """Probability of no visit up to and including each day, shape (n, 731).

        S_j = product over days 1..j of (1 - hazard). Example: hazard 0.01 on every day gives
        S_30 = 0.99 ** 30 = 0.740.
        """
        return np.cumprod(1.0 - self.hazards, axis=1)


# --- Evaluation of one prediction against the truth ---------------------------------------

BRIER_GRID_STEP_DAYS = 5  # the integrated Brier score is averaged over days 5, 10, ..., 365
THRESHOLD_GRID = tuple(np.round(np.concatenate([np.arange(0.05, 0.91, 0.05), np.arange(0.91, 0.995, 0.01)]), 2))  # to 0.99, finer above 0.9
HORIZON_MONTHS_TO_DAYS = {3: 90, 6: 180, 9: 270, 12: 365}


def align(pred: NextVisitPrediction, truth: pd.DataFrame) -> np.ndarray:
    """Hazards of the customers of ``truth``, in the order of ``truth``. A missing customer raises ValueError."""
    pos = pd.Series(np.arange(pred.n_customers), index=pred.customer_ids)
    missing = set(truth.customer_id) - set(pos.index)
    if missing:
        raise ValueError(f"{len(missing)} customers of the truth have no prediction, for example {sorted(missing)[:3]}")
    return pred.hazards[pos.loc[truth.customer_id].to_numpy()]


def evaluate_timing(pred: NextVisitPrediction, truth: pd.DataFrame, n_resamples: int = BOOTSTRAP_RESAMPLES,
                    seed: int = 6140) -> dict[str, pd.DataFrame]:
    """Time-dependent AUC, Brier score and integrated Brier score of the step 1 hazards, from the origin.

    For each cut-off t (days from the origin): cases are customers with a visit by t, controls those
    with no visit after t; the score is the predicted chance of a visit by t. The end of the data (day 365)
    counts as observed, so nobody is censored before it unless the truth says so; the share is reported.
    Customers whose days waited are 731 or more form a separate group (no score); customers whose
    d0 + t is past day 730 are scored to day 730 (a lower bound). Both counts are reported.
    Output: {"timing": table per cut-off, "timing_ci": bootstrap intervals, "reliability": rule per horizon}.
    Example: oracle predictions give AUC 1.0 at every cut-off.
    """
    from schedpred import evaluation_bootstrap as boot
    from schedpred import evaluation_metrics as em

    hazards = align(pred, truth)
    w = truth.sample_weight.to_numpy(float)
    time, event = truth.time_day.to_numpy(float), truth.event.to_numpy(int)
    g = em.censoring_survival(time, event, w)
    cutoffs = np.array(AUC_CUTOFFS_DAYS)
    probs, clamped, beyond = em.cumulative_probability(hazards, truth.days_waited_at_origin.to_numpy(), cutoffs)
    grid = np.arange(BRIER_GRID_STEP_DAYS, em.FOLLOW_UP_DAYS + 1, BRIER_GRID_STEP_DAYS)
    grid_probs, _, _ = em.cumulative_probability(hazards, truth.days_waited_at_origin.to_numpy(), grid)
    rows, fns = [], {}
    for j, t in enumerate(cutoffs):
        case, control = (event == 1) & (time <= t), (time > t) | ((event == 0) & (time >= t))
        score = probs[:, j]
        rows.append({"cutoff_days": int(t), "auc": em.time_dependent_auc(score, case, control, w),
                     "brier": em.brier_ipcw(score, time, event, g, int(t), w),
                     "n_cases": int(case.sum()), "n_controls": int(control.sum()),
                     "n_beyond_731_days_waited": int(beyond.sum()), "n_clamped_at_day_730": int(clamped[:, j].sum())})
        fns[int(t)] = (lambda idx, s=score, c=case, k=control: em.time_dependent_auc(s[idx], c[idx], k[idx], w[idx]))
    timing = pd.DataFrame(rows)
    timing["integrated_brier"] = em.integrated_brier(grid_probs, grid, time, event, g, w)
    timing["share_censored_before_365"] = float(((event == 0) & (time < em.FOLLOW_UP_DAYS)).mean())
    ci_rows = []
    for t, fn in fns.items():
        r = boot.paired_bootstrap({"model": fn}, truth.strata_id.to_numpy(), n_resamples, seed).iloc[0]
        ci_rows.append({"cutoff_days": t, "auc": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high})
    ci = pd.DataFrame(ci_rows)
    by_days = {int(r.cutoff_days): r.ci_low for r in ci.itertuples()}
    reliability = pd.DataFrame([{"horizon_months": m, "cutoff_days": d, "auc_ci_low": by_days.get(d, float("nan")),
                                 "meets_rule": bool(by_days.get(d, float("nan")) >= AUC_LOWER_BOUND_RULE)}
                                for m, d in HORIZON_MONTHS_TO_DAYS.items()])
    reliable = boot.reliable_horizon({m: by_days[d] for m, d in HORIZON_MONTHS_TO_DAYS.items() if d in by_days})
    reliability["longest_reliable_horizon_months"] = reliable if reliable is not None else np.nan
    return {"timing": timing, "timing_ci": ci, "reliability": reliability}


def evaluate_chain_step1(pred: NextVisitPrediction, truth: pd.DataFrame, visit_day_level: float = 0.5) -> pd.DataFrame:
    """Error of the predicted date of the first visit: the first day on which the chance of a visit reaches ``visit_day_level``
    alpha (default 0.5: the median date; see ``evaluation_metrics.visit_day_at_level`` and ``chain_step_errors``).
    Customers with no predicted visit within two years are not given day 731; they are counted in the column n_no_date."""
    from schedpred import evaluation_metrics as em

    day = em.visit_day_at_level(align(pred, truth), truth.days_waited_at_origin.to_numpy(), visit_day_level)
    out = em.chain_step_errors(day, truth.visit_day_1.to_numpy(), weight=truth.sample_weight.to_numpy(float))
    return pd.DataFrame([{"chain_step": 1, "visit_day_level": visit_day_level, "n_no_date": int(np.isnan(day).sum()), **out}])


def disease_sets(dose_probs: pd.DataFrame, customer_ids, threshold) -> list[set]:
    """Set of diseases per customer whose best candidate probability reaches ``threshold`` (a number or one per customer)."""
    best = dose_probs.groupby(["customer_id", "disease"]).prob.max().reset_index()
    thr = pd.Series(np.broadcast_to(np.asarray(threshold, float), (len(customer_ids),)), index=list(customer_ids))
    best = best[best.prob >= best.customer_id.map(thr)]
    by = best.groupby("customer_id").disease.agg(lambda s: set(s))  # sets also when the column has the pandas string type
    return [set(by.get(c, set())) for c in customer_ids]


MIN_POSITIVE_DOSES = 50  # an age group gets its own dose threshold only with at least this many true doses ...
MIN_POSITIVE_CUSTOMERS = 20  # ... from at least this many different customers


def select_dose_thresholds(held: pd.DataFrame, dose_probs: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Dose threshold per age group on held-out customers: one shared rule for every model, so the models are compared on the same rule.

    ``held`` has one row per held-out customer with a true first visit: customer_id, age_bin, diseases_1 (the true
    disease set), weight. An age group gets its own threshold (the grid value with the best micro F1 inside the group)
    only if it has at least 50 true doses (customer and disease pairs) from at least 20 different customers; every other
    group uses the common threshold, the best micro F1 over all groups pooled.
    Output: (table age_bin, n_positive_doses, n_customers, threshold, uses_common_threshold; the common threshold).
    Example: a group with 49 true doses or with 19 customers uses the common threshold.
    """
    from schedpred import evaluation_metrics as em

    ids = held.customer_id.to_numpy()
    true_sets = [set(x or ()) for x in held.diseases_1]
    w = held.sample_weight.to_numpy(float)
    age = held.age_bin.fillna("unknown").to_numpy()

    def best(rows: np.ndarray) -> float:
        if len(rows) == 0:
            return 0.5
        scored = [(em.precision_recall_f1(disease_sets(dose_probs, ids[rows], th), [true_sets[i] for i in rows], w[rows])["micro_f1"], th)
                  for th in THRESHOLD_GRID]
        scored = [s for s in scored if s[0] == s[0]]
        return max(scored)[1] if scored else 0.5

    common = best(np.arange(len(ids)))
    out = []
    for grp in sorted(set(age)):
        rows = np.flatnonzero(age == grp)
        n_pos = int(sum(len(true_sets[i]) for i in rows))
        n_cust = int(sum(1 for i in rows if true_sets[i]))
        own = n_pos >= MIN_POSITIVE_DOSES and n_cust >= MIN_POSITIVE_CUSTOMERS
        out.append({"age_bin": grp, "n_positive_doses": n_pos, "n_customers": n_cust,
                    "threshold": best(rows) if own else common, "uses_common_threshold": not own})
    return pd.DataFrame(out), common


def evaluate_dose_sets(pred: NextVisitPrediction, truth: pd.DataFrame, thresholds: dict) -> dict[str, pd.DataFrame]:
    """Precision, recall, F1 and exact match of the disease set at step 1, on all test customers with a true first visit.

    The unit is a (customer, disease) pair at the true first visit. ``thresholds`` are the thresholds the model chose on the
    held-out set of the TRAINING period (the thresholds.json of the model: "all" is the common threshold, the other keys are
    age groups; a group without a key uses the common one); nothing is tuned on the test year. The scores are computed once
    with these thresholds and once with the common threshold for every group (sensitivity check).
    Output: {"dose_sets": one row of scores, "dose_sets_common_threshold": the same with the common threshold,
    "dose_thresholds": the thresholds used, per age group, and the common one}.
    Example: oracle predictions (probability 0.9 for the true diseases, 0.1 for a wrong one) with threshold 0.5 give F1 1.0.
    """
    from schedpred import evaluation_metrics as em

    if "all" not in thresholds:
        raise ValueError('thresholds must have the key "all" (the common threshold)')
    t = truth[truth.visit_day_1.notna()].reset_index(drop=True)
    common = float(thresholds["all"])
    thr = t.age_bin.fillna("unknown").map({k: float(v) for k, v in thresholds.items() if k != "all"}).fillna(common).to_numpy(float)
    ids, w = t.customer_id.to_numpy(), t.sample_weight.to_numpy(float)
    true_sets = [set(x or ()) for x in t.diseases_1]

    def scores(threshold):
        sets = disease_sets(pred.dose_probs, ids, threshold)
        prf = em.precision_recall_f1(sets, true_sets, w)
        prf["exact_set_match"] = em.exact_set_match(sets, true_sets, w)
        prf["n_visits_scored"] = int(len(ids))
        return pd.DataFrame([prf])

    rows = [{"age_bin": k, "threshold": float(v), "uses_common_threshold": False} for k, v in thresholds.items() if k != "all"]
    rows.append({"age_bin": "(common)", "threshold": common, "uses_common_threshold": True})
    return {"dose_sets": scores(thr), "dose_sets_common_threshold": scores(common), "dose_thresholds": pd.DataFrame(rows)}


def evaluate_reminder(pred: NextVisitPrediction, truth: pd.DataFrame) -> pd.DataFrame:
    """Reminder ranking among customers with a dose past due at the origin (one row per weeks and top share).

    Score: predicted chance of no visit within w weeks. Truth: no visit within w weeks. Reported: AUC, and
    precision and recall among the top 5, 10 and 20 percent of the overdue customers.
    """
    from schedpred import evaluation_metrics as em

    over = truth.overdue_at_origin.to_numpy() == 1
    sub = truth[over]
    haz = align(pred, truth)[over]
    rows = []
    for wk in REMINDER_WEEKS:
        prob, _, _ = em.cumulative_probability(haz, sub.days_waited_at_origin.to_numpy(), 7 * wk)
        score = 1.0 - prob
        no_visit = ~((sub.event.to_numpy() == 1) & (sub.time_day.to_numpy() <= 7 * wk))
        w = sub.sample_weight.to_numpy(float)
        auc = em.time_dependent_auc(score, no_visit, ~no_visit, w)
        for frac in REMINDER_TOP_FRACTIONS:
            top = em.top_n_precision_recall(score, no_visit, frac, w)
            rows.append({"weeks": wk, "top_fraction": frac, "n_overdue": int(over.sum()), "auc": auc, **top})
    return pd.DataFrame(rows)


def evaluate_demand(forecast: pd.DataFrame, actual: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Weekly demand WAPE by horizon (3, 6, 9, 12 months after the origin).

    Input: forecast and actual tables with columns disease, week_start, doses (actual from weekly_doses,
    split to diseases with the same vaccine_disease table as the forecast); the origin. Weeks present in
    only one table count as 0 in the other. Output: DataFrame horizon_months, n_weeks, wape.
    Example: actual 100, 120, 80 and forecast 90, 130, 100 give 40 / 300 = 0.133.
    """
    from schedpred import evaluation_metrics as em

    both = forecast.merge(actual, on=["disease", "week_start"], how="outer", suffixes=("_forecast", "_actual")).fillna(0.0)
    both["week_start"] = pd.to_datetime(both.week_start)
    rows = []
    for months in HORIZON_MONTHS_TO_DAYS:
        part = both[(both.week_start > pd.Timestamp(origin)) &
                    (both.week_start <= pd.Timestamp(origin) + pd.DateOffset(months=months))]
        rows.append({"horizon_months": months, "n_weeks": int(part.week_start.nunique()),
                     "wape": em.wape(part.doses_actual, part.doses_forecast)})
    return pd.DataFrame(rows)


def _dose_counts(pred: NextVisitPrediction, truth: pd.DataFrame, thresholds: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per customer, the true positives, false positives and false negatives of the disease set of the first visit.

    The thresholds are those of the model (age group key, or "all"); customers without a true first visit count 0 everywhere.
    Output: three float arrays in the order of ``truth``.
    """
    first = truth.visit_day_1.notna().to_numpy()
    true_sets = [set(x or ()) if f else set() for x, f in zip(truth.diseases_1, first)]
    thr_map = {k: float(v) for k, v in thresholds.items() if k != "all"}
    thr = truth.age_bin.fillna("unknown").map(thr_map).fillna(float(thresholds["all"])).to_numpy(float)
    sets = disease_sets(pred.dose_probs, truth.customer_id.to_numpy(), thr)
    tp = np.array([len(s & t) if f else 0 for s, t, f in zip(sets, true_sets, first)], float)
    fp = np.array([len(s - t) if f else 0 for s, t, f in zip(sets, true_sets, first)], float)
    fn = np.array([len(t - s) if f else 0 for s, t, f in zip(sets, true_sets, first)], float)
    return tp, fp, fn


def evaluate_groups(pred: NextVisitPrediction, truth: pd.DataFrame, thresholds: dict, category_labels: pd.Series | None = None,
                    visit_day_level: float = 0.5) -> pd.DataFrame:
    """Every main metric inside each group: age group, customer type, history length, vaccine category.

    Metrics per group: AUC and Brier score at 90 and 365 days, micro F1 of the disease set of the first visit (thresholds of
    the model) and the censored error of the median date of the first visit. A group with fewer than 30 customers gets
    no number and a note. category_labels: Series customer_id -> vaccine category, set from the candidate doses at the origin
    (``evaluation_truth.candidate_category_labels``); when it is None a row says the split was not computed.
    Output: DataFrame split, group, n_customers, auc_90, auc_365, brier_90, brier_365, micro_f1, chain_step1_mae_censored, note.
    """
    from schedpred import evaluation_bootstrap as boot
    from schedpred import evaluation_metrics as em

    prob, _, _ = em.cumulative_probability(align(pred, truth), truth.days_waited_at_origin.to_numpy(), np.array([90, 365]))
    time, event, w = truth.time_day.to_numpy(float), truth.event.to_numpy(int), truth.sample_weight.to_numpy(float)
    g = em.censoring_survival(time, event, w)
    tp, fp, fn = _dose_counts(pred, truth, thresholds)
    median = em.visit_day_at_level(align(pred, truth), truth.days_waited_at_origin.to_numpy(), visit_day_level)
    first_day = truth.visit_day_1.to_numpy(float)

    def auc_at(j, t):
        case, control = (event == 1) & (time <= t), (time > t) | ((event == 0) & (time >= t))
        return lambda idx: em.time_dependent_auc(prob[idx, j], case[idx], control[idx], w[idx])

    metric_fns = {
        "auc_90": auc_at(0, 90), "auc_365": auc_at(1, 365),
        "brier_90": lambda idx: em.brier_ipcw(prob[idx, 0], time[idx], event[idx], g, 90, w[idx]),
        "brier_365": lambda idx: em.brier_ipcw(prob[idx, 1], time[idx], event[idx], g, 365, w[idx]),
        "micro_f1": lambda idx: _micro_f1(tp[idx], fp[idx], fn[idx], w[idx]),
        "chain_step1_mae_censored": lambda idx: em.chain_step_errors(median[idx], first_day[idx], weight=w[idx])["mae_censored"],
    }
    parts = []
    splits = {"age_bin": truth.age_bin, "customer_type": truth.customer_type, "history_group": truth.history_group}
    if category_labels is not None:
        splits["vaccine_category"] = truth.customer_id.map(category_labels)
    for name, labels in splits.items():
        merged = None
        for mname, fn_ in metric_fns.items():
            table = boot.metrics_by_group(fn_, labels).rename(columns={"value": mname})
            merged = table if merged is None else merged.merge(table[["group", mname]], on="group")
        merged.insert(0, "split", name)
        parts.append(merged)
    if category_labels is None:
        parts.append(pd.DataFrame([{"split": "vaccine_category", "group": "(not computed)", "n_customers": 0,
                                    "note": "no disease-to-category table was passed"}]))
    return pd.concat(parts, ignore_index=True)


def dose_pairs(pred: NextVisitPrediction, truth: pd.DataFrame) -> pd.DataFrame:
    """One row per (customer, disease) at the true first visit: the disease-level unit of the fuller metrics.

    Customers with a true first visit only. score = the best probability of the disease among the customer's candidates (0 for a true
    disease that is not a candidate: a missed dose); label = the disease is in the true set. Columns: customer_id, disease, score,
    label, sample_weight, age_bin. Candidates of a disease the customer did not get are the negatives.
    Example: a customer who got flu and has candidates flu (0.8) and polio (0.3): rows (flu, 0.8, 1) and (polio, 0.3, 0).
    """
    t = truth[truth.visit_day_1.notna()]
    best = pred.dose_probs[pred.dose_probs.customer_id.isin(set(t.customer_id))].groupby(["customer_id", "disease"], as_index=False).prob.max()
    true_rows = pd.DataFrame([(c, d) for c, ds in zip(t.customer_id, t.diseases_1) for d in (ds or ())], columns=["customer_id", "disease"])
    true_rows["label"] = 1
    pairs = best.merge(true_rows, on=["customer_id", "disease"], how="outer")
    pairs["label"] = pairs.label.fillna(0).astype(int)
    pairs["score"] = pairs.prob.fillna(0.0)
    info = t.set_index("customer_id")[["sample_weight", "age_bin"]]
    pairs = pairs.join(info, on="customer_id")
    return pairs[["customer_id", "disease", "score", "label", "sample_weight", "age_bin"]].reset_index(drop=True)


def evaluate_dose_metrics(pred: NextVisitPrediction, truth: pd.DataFrame, thresholds: dict, vaccine_groups: pd.Series | None = None,
                          n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 6140, cindex_resamples: int = 200) -> dict[str, pd.DataFrame]:
    """The fuller disease-level metrics, weighted by sample_weight, with customer bootstrap intervals.

    Tables (all named dose_*): dose_metrics (PR-AUC, ROC-AUC, log-loss, calibration error, micro F1 at the threshold, with 95% bootstrap
    intervals from ``n_resamples`` resamples by customer), dose_roc_curve, dose_pr_curve, dose_calibration (ten bins), dose_by_disease
    (per disease: counts, PR-AUC, precision, recall, F1 at the threshold), dose_confusion (true and false positives and negatives at
    the threshold, as customer-disease pairs and weighted), dose_by_vaccine_group (the same scores per vaccine group when
    ``vaccine_groups``, a Series indexed by (customer_id, disease), is given) and c_index (Harrell's C-index of the 365-day chance of a
    visit against the real return time, with an interval from ``cindex_resamples`` resamples).
    ``thresholds``: the dose thresholds of the model (set (a)). Example: oracle predictions give PR-AUC 1.0 and a calibration error near 0.
    """
    from schedpred import evaluation_metrics as em

    pairs = dose_pairs(pred, truth)
    common = float(thresholds["all"])
    thr = pairs.age_bin.fillna("unknown").map({k: float(v) for k, v in thresholds.items() if k != "all"}).fillna(common).to_numpy(float)
    score, y, w = pairs.score.to_numpy(float), pairs.label.to_numpy(int), pairs.sample_weight.to_numpy(float)
    call = score >= thr

    def micro_f1(weights):
        tp, fp, fn = (weights * (call & (y == 1))).sum(), (weights * (call & (y == 0))).sum(), (weights * (~call & (y == 1))).sum()
        return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")

    codes, cust_names = pd.factorize(pairs.customer_id)
    n_cust = len(cust_names)

    def with_counts(fn):  # a metric of a customer resample: customers drawn with repeats become pair weights
        return lambda idx: fn(w * np.bincount(idx, minlength=n_cust)[codes])

    fns = {"pr_auc": with_counts(lambda ww: em.average_precision(score, y, ww)), "roc_auc": with_counts(lambda ww: em.roc_auc(score, y, ww)),
           "log_loss": with_counts(lambda ww: em.log_loss(score, y, ww)),
           "calibration_error": with_counts(lambda ww: em.calibration_table(score, y, ww)[1]), "micro_f1": with_counts(micro_f1)}
    from schedpred import evaluation_bootstrap as boot

    strata = np.zeros(n_cust, dtype=int)
    ci = boot.paired_bootstrap(fns, strata, n_resamples, seed)
    ci = ci[ci.kind == "model"].drop(columns="kind").rename(columns={"name": "metric"})
    ci["n_pairs"] = len(pairs)
    cal, _ = em.calibration_table(score, y, w)
    rows = []
    for d, g in pairs.groupby("disease"):
        sc, yy, ww = g.score.to_numpy(float), g.label.to_numpy(int), g.sample_weight.to_numpy(float)
        gt = thr[g.index]
        hit = sc >= gt
        tp, fp, fn = (ww * (hit & (yy == 1))).sum(), (ww * (hit & (yy == 0))).sum(), (ww * (~hit & (yy == 1))).sum()
        rows.append({"disease": d, "n_pairs": len(g), "n_true": int(yy.sum()), "pr_auc": em.average_precision(sc, yy, ww),
                     "precision": tp / (tp + fp) if tp + fp else float("nan"), "recall": tp / (tp + fn) if tp + fn else float("nan"),
                     "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")})
    by_disease = pd.DataFrame(rows)
    scored = by_disease[by_disease.n_true > 0]
    macro = pd.DataFrame([{"n_diseases": len(scored), "macro_pr_auc": scored.pr_auc.mean(), "macro_precision": scored.precision.mean(),
                           "macro_recall": scored.recall.mean(), "macro_f1": scored.f1.mean()}])  # each disease scored on its own, then averaged
    conf = pd.DataFrame([{"true_positive": int((call & (y == 1)).sum()), "false_positive": int((call & (y == 0)).sum()),
                          "false_negative": int((~call & (y == 1)).sum()), "true_negative": int((~call & (y == 0)).sum()),
                          "weighted_true_positive": float((w * (call & (y == 1))).sum()), "weighted_false_positive": float((w * (call & (y == 0))).sum()),
                          "weighted_false_negative": float((w * (~call & (y == 1))).sum()), "weighted_true_negative": float((w * (~call & (y == 0))).sum())}])
    out = {"dose_metrics": ci, "dose_roc_curve": em.curve_points(score, y, w, "roc"), "dose_pr_curve": em.curve_points(score, y, w, "pr"),
           "dose_calibration": cal, "dose_by_disease": by_disease, "dose_macro": macro, "dose_confusion": conf}
    if vaccine_groups is not None:
        lookup = vaccine_groups.to_dict()
        grp = [lookup.get(k) for k in zip(pairs.customer_id, pairs.disease)]
        gr = []
        for name in sorted({g for g in grp if g}):
            m = np.array([g == name for g in grp])
            sc, yy, ww, hit = score[m], y[m], w[m], call[m]
            tp, fp, fn = (ww * (hit & (yy == 1))).sum(), (ww * (hit & (yy == 0))).sum(), (ww * (~hit & (yy == 1))).sum()
            gr.append({"vaccine_group": name, "n_pairs": int(m.sum()), "n_true": int(yy.sum()), "n_customers": int(pairs.customer_id[m].nunique()),
                       "pr_auc": em.average_precision(sc, yy, ww), "log_loss": em.log_loss(sc, yy, ww),
                       "precision": tp / (tp + fp) if tp + fp else float("nan"), "recall": tp / (tp + fn) if tp + fn else float("nan"),
                       "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")})
        out["dose_by_vaccine_group"] = pd.DataFrame(gr)
    # C-index: the 365-day chance of a visit against the real return time (customers without a visit are censored at the end)
    risk, _, _ = em.cumulative_probability(align(pred, truth), truth.days_waited_at_origin.to_numpy(), 365)
    t_, e_, ww_ = truth.time_day.to_numpy(float), truth.event.to_numpy(int), truth.sample_weight.to_numpy(float)
    risk = np.asarray(risk).ravel()
    c_full = em.concordance_index(risk, t_, e_, ww_)
    draws = [em.concordance_index(risk[i], t_[i], e_[i], ww_[i]) for i in
             (np.random.default_rng([seed, r]).integers(0, len(risk), len(risk)) for r in range(cindex_resamples))]
    out["c_index"] = pd.DataFrame([{"c_index": c_full, "ci_low": float(np.nanpercentile(draws, 2.5)) if draws else float("nan"),
                                    "ci_high": float(np.nanpercentile(draws, 97.5)) if draws else float("nan"),
                                    "n_resamples": cindex_resamples, "n_customers": len(risk)}])
    return out


def evaluate_dose_set_metrics(pred: NextVisitPrediction, truth: pd.DataFrame, thresholds: dict, candidates: pd.DataFrame, spells: pd.DataFrame,
                              true_dose_sets: pd.DataFrame) -> pd.DataFrame:
    """Precision, recall, F1 and exact match on DOSE sets after the diseases are combined into doses .

    The candidate table of the test spells travels with the run. The disease probabilities of each customer are combined into doses with
    ``due_dates_products.combine_diseases_into_doses`` (a 6-in-1 dose is one dose with the mean probability of its diseases) and a dose is
    predicted when its probability reaches the threshold of the customer's age group (the thresholds of the model). A predicted dose is a hit
    when its set of diseases equals the disease set of a true dose of the customer at the first visit (``evaluation_truth.true_dose_sets_step1``).
    Precision, recall and F1 are micro (every dose counts once) and weighted by sample_weight; exact match = the customer's predicted dose
    sets equal the true ones. Output: one row (precision, recall, micro_f1, exact_set_match, n_visits_scored, n_true_doses, n_predicted_doses).
    Example: a 6-in-1 dose predicted whole against a 6-in-1 dose given: one hit, F1 1.0 (per disease it would count as six hits).
    """
    from schedpred.due_dates_products import combine_diseases_into_doses

    t = truth[truth.visit_day_1.notna()].reset_index(drop=True)
    common = float(thresholds["all"])
    thr = dict(zip(t.customer_id, t.age_bin.fillna("unknown").map({k: float(v) for k, v in thresholds.items() if k != "all"}).fillna(common)))
    test = spells[spells.split.eq("test")][["spell_id", "customer_id"]]
    cand = candidates.merge(test, on="spell_id")
    cand = cand[cand.customer_id.isin(set(t.customer_id))]
    probs = pred.dose_probs[pred.dose_probs.customer_id.isin(set(t.customer_id))]
    doses = combine_diseases_into_doses(probs[["customer_id", "candidate_id", "disease", "prob"]], cand, threshold=0.0)
    doses = doses[doses.prob >= doses.customer_id.map(thr)]
    predicted = {c: {tuple(sorted(x)) for x in g.diseases} for c, g in doses.groupby("customer_id")}
    truth_sets = {c: {tuple(sorted(x)) for x in g.diseases} for c, g in true_dose_sets.groupby("customer_id")}
    w = dict(zip(t.customer_id, t.sample_weight))
    tp = fp = fn = exact = total = 0.0
    n_true = n_pred = 0
    for c in t.customer_id:
        p, r = predicted.get(c, set()), truth_sets.get(c, set())
        hit = len(p & r)
        tp += w[c] * hit
        fp += w[c] * (len(p) - hit)
        fn += w[c] * (len(r) - hit)
        exact += w[c] * (p == r)
        total += w[c]
        n_true += len(r)
        n_pred += len(p)
    return pd.DataFrame([{"precision": tp / (tp + fp) if tp + fp else float("nan"), "recall": tp / (tp + fn) if tp + fn else float("nan"),
                          "micro_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan"),
                          "exact_set_match": exact / total if total else float("nan"), "n_visits_scored": len(t),
                          "n_true_doses": n_true, "n_predicted_doses": n_pred}])


def compare_dose_metrics(preds: dict, thresholds: dict, truth: pd.DataFrame, reference: str, n_resamples: int = BOOTSTRAP_RESAMPLES,
                         seed: int = 6140) -> pd.DataFrame:
    """Paired bootstrap between models on the disease-level metrics (PR-AUC, log-loss, micro F1).

    Input: {model name: NextVisitPrediction}, {model name: thresholds dict}, the truth table, the reference model name, resamples, seed.
    The same customer resamples are used for every model, so the interval of the difference to the reference is paired. Output: DataFrame
    metric, name, kind ("model" or "difference to <reference>"), estimate, ci_low, ci_high, n_resamples.
    Example: models a and b, 1,000 resamples: for each metric the rows a, b and "b - a" with their intervals.
    """
    from schedpred import evaluation_bootstrap as boot
    from schedpred import evaluation_metrics as em

    t = truth[truth.visit_day_1.notna()]
    customers = pd.Index(sorted(t.customer_id))
    n_cust = len(customers)
    parts = {}
    for name, pred in preds.items():
        pairs = dose_pairs(pred, truth)
        common = float(thresholds[name]["all"])
        thr = pairs.age_bin.fillna("unknown").map({k: float(v) for k, v in thresholds[name].items() if k != "all"}).fillna(common).to_numpy(float)
        parts[name] = (pairs.score.to_numpy(float), pairs.label.to_numpy(int), pairs.sample_weight.to_numpy(float),
                       customers.get_indexer(pairs.customer_id), pairs.score.to_numpy(float) >= thr)

    def metric_fn(name, which):
        score, y, w, codes, call = parts[name]

        def fn(idx):
            ww = w * np.bincount(idx, minlength=n_cust)[codes]
            if which == "pr_auc":
                return em.average_precision(score, y, ww)
            if which == "log_loss":
                return em.log_loss(score, y, ww)
            tp, fp, fn_ = (ww * (call & (y == 1))).sum(), (ww * (call & (y == 0))).sum(), (ww * (~call & (y == 1))).sum()
            return 2 * tp / (2 * tp + fp + fn_) if 2 * tp + fp + fn_ > 0 else float("nan")
        return fn

    out = []
    for which in ("pr_auc", "log_loss", "micro_f1"):
        res = boot.paired_bootstrap({m: metric_fn(m, which) for m in preds}, np.zeros(n_cust, dtype=int), n_resamples, seed, reference)
        out.append(res.assign(metric=which))
    cols = ["metric", "name", "kind", "estimate", "ci_low", "ci_high", "n_resamples"]
    return pd.concat(out, ignore_index=True)[cols]


def evaluate_run(run_dir, pred: NextVisitPrediction, truth: pd.DataFrame, thresholds: dict, n_resamples: int = BOOTSTRAP_RESAMPLES,
                 category_labels: pd.Series | None = None, seed: int = 6140, visit_day_level: float = 0.5,
                 vaccine_groups: pd.Series | None = None, cindex_resamples: int = 200, candidates: pd.DataFrame | None = None,
                 spells: pd.DataFrame | None = None, true_dose_sets: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Compute every step 1 metric and write one CSV per table into ``<run_dir>/metrics/``.

    Tables: timing, timing_ci, reliability, chain_step, dose_sets, dose_thresholds, reminder, groups, and the fuller disease-level tables of
    ``evaluate_dose_metrics`` (dose_metrics, dose_roc_curve, dose_pr_curve, dose_calibration, dose_by_disease, dose_confusion, dose_by_vaccine_group, c_index).
    ``thresholds``: the dose thresholds of the model, set (a), chosen at the TRUE visit date on its held-out set of the training period (used for the step 1 disease sets only). ``visit_day_level``: alpha of the predicted day (default 0.5).
    Returns the tables. Example: evaluate_run("experiments/results/2026-12-01_oracle", pred, truth, {"all": 0.5}, 200).
    """
    from pathlib import Path

    tables = evaluate_timing(pred, truth, n_resamples, seed)
    tables["chain_step"] = evaluate_chain_step1(pred, truth, visit_day_level)
    tables.update(evaluate_dose_sets(pred, truth, thresholds))
    tables["reminder"] = evaluate_reminder(pred, truth)
    tables["groups"] = evaluate_groups(pred, truth, thresholds, category_labels, visit_day_level)
    if candidates is not None and spells is not None and true_dose_sets is not None:  # the candidate table travels with the run
        tables["dose_set_metrics"] = evaluate_dose_set_metrics(pred, truth, thresholds, candidates, spells, true_dose_sets)
    keep = truth[truth.is_visit_beyond_730_days == 0] if "is_visit_beyond_730_days" in truth else truth
    if len(keep) < len(truth):  # the same timing metrics without the customers whose true visit the models cannot date (beyond day 730)
        without = evaluate_timing(pred, keep.reset_index(drop=True), n_resamples, seed)
        tables.update({f"{name}_without_visit_beyond_730_days": table for name, table in without.items()})
        tables["chain_step_without_visit_beyond_730_days"] = evaluate_chain_step1(pred, keep.reset_index(drop=True), visit_day_level)
    tables.update(evaluate_dose_metrics(pred, truth, thresholds, vaccine_groups, n_resamples, seed, cindex_resamples))
    out = Path(run_dir) / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    return tables


def read_table(folder, name: str, filters: list | None = None) -> pd.DataFrame:
    """Read ``<folder>/<name>.parquet`` with pandas, so the column types are the ones the files were written with
    (nullable Int64, boolean and string columns stay as they are; list columns are read as lists).

    A reader that drops the pandas metadata changes these types (Int64 becomes float64, boolean becomes object) and changes the
    features of the hazard model for about 9% of the customers, so every table is read with ``pandas.read_parquet``.
    The candidate table of the full population is written as candidates_part_<k>.parquet: without candidates.parquet the parts are
    read in name order. ``filters`` (pyarrow row filters, for example [("customer_id", "in", ids)]) keeps only the matching rows
    while reading, so the other rows never take memory.
    Example: read_table(config.SYNTHETIC_DIR / "processed", "visits").
    """
    from pathlib import Path

    path = Path(folder) / f"{name}.parquet"
    parts = sorted(Path(folder).glob(f"{name}_part_*.parquet")) if not path.exists() else []
    if parts:
        return pd.concat([pd.read_parquet(f, filters=filters) for f in parts], ignore_index=True)
    return pd.read_parquet(path, filters=filters)


def read_prediction(run_dir, chain_step: int = 1) -> NextVisitPrediction:
    """Read ``<run_dir>/predictions/next_visit.parquet`` and ``dose_probs.parquet`` (clauses 5.2 and 5.3) for one chain step.

    Output: NextVisitPrediction of that step. Example: read_prediction("experiments/results/2026-12-01_hazard_pilot").
    """
    from pathlib import Path

    folder = Path(run_dir) / "predictions"
    nv = read_table(folder, "next_visit")
    nv = nv[nv.chain_step == chain_step]
    cols = [f"hazard_{j:03d}" for j in range(1, HAZARD_DAYS + 1)]
    dp = read_table(folder, "dose_probs")
    dp = dp[dp.chain_step == chain_step][["customer_id", "candidate_id", "disease", "prob"]]
    return NextVisitPrediction(nv.customer_id.to_numpy(), nv[cols].to_numpy(float), dp.reset_index(drop=True))


def evaluate_candidate_level(pred: NextVisitPrediction, candidates: pd.DataFrame, spells: pd.DataFrame, given: pd.DataFrame,
                             true_doses: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Candidate-level scores at step 1, with the ceiling that doses outside the candidate list put on recall.

    A candidate is predicted when its probability is at least ``threshold``. ``given`` are the candidates really
    given (``evaluation_truth.given_candidates_step1``), ``true_doses`` all provider doses of the visit
    (``true_doses_step1``). Reported: precision and recall among candidates, the number of true doses, the share
    that is not a candidate, and the best recall any candidate-based model could reach (1 minus that share).
    Example: 100 true doses, 70 of them candidates: share_true_doses_not_candidates 0.30, recall ceiling 0.70.
    """
    te = spells[spells.split.eq("test")][["spell_id", "customer_id"]]
    cand = candidates.merge(te, on="spell_id")[["customer_id", "candidate_id"]].drop_duplicates()
    probs = pred.dose_probs.drop_duplicates(["customer_id", "candidate_id"])
    probs = probs[probs.prob >= threshold][["customer_id", "candidate_id"]]
    gv = given[["customer_id", "candidate_id"]].drop_duplicates()
    hit = probs.merge(gv, on=["customer_id", "candidate_id"])
    n_true = len(true_doses)
    n_given = len(gv)
    return pd.DataFrame([{
        "threshold": threshold, "n_predicted": len(probs), "n_true_doses": n_true, "n_true_doses_that_are_candidates": n_given,
        "share_true_doses_not_candidates": 1.0 - n_given / n_true if n_true else float("nan"),
        "recall_ceiling": n_given / n_true if n_true else float("nan"),
        "precision": len(hit) / len(probs) if len(probs) else float("nan"),
        "recall_among_candidates": len(hit) / n_given if n_given else float("nan"),
        "recall_of_all_true_doses": len(hit) / n_true if n_true else float("nan")}])


PART2_TABLES = ("customer", "dose_history", "regimen", "calendar_week", "weekly_doses")
PART3_TABLES = ("vaccine_disease", "visits", "spells", "candidates")


def part3_folder(source: str, sample: int | None = None):
    """The folders of part 2 and part 3 and the label of what is read: (base, part3, label).

    source "synthetic": data/synthetic/processed/ for both. source "real": part 2 from data/processed/; part 3 from
    data/processed/part3_sample_<sample>/ (the smallest one when ``sample`` is None), or from data/processed/ itself when ``sample`` is
    config.SAMPLE_TOTAL (500,000: the full population, whose candidates are in candidates_part_<k>.parquet).
    Example: part3_folder("real", 50000) -> (data/processed, data/processed/part3_sample_50000, "real, part3_sample_50000").
    """
    import re

    from schedpred import config

    base = (config.SYNTHETIC_DIR / "processed") if source == "synthetic" else config.PROCESSED_DIR
    if source != "real":
        return base, base, source
    if sample == config.SAMPLE_TOTAL and (base / "spells.parquet").exists():
        return base, base, "real, full population"
    found = sorted(base.glob("part3_sample_*"), key=lambda p: int(re.sub(r"\D", "", p.name) or 0))
    wanted = [p for p in found if sample is not None and p.name == f"part3_sample_{sample}"]
    if not (wanted or (sample is None and found)):
        raise FileNotFoundError(f"no folder part3_sample_{sample} in {base}")
    part3 = (wanted or found)[0]
    return base, part3, f"real, {part3.name}"


def load_tables(source: str, sample: int | None = None, customer_ids=None, weekly_doses: bool = True) -> tuple[dict, str]:
    """Read the part 2 and part 3 tables of the data contract.

    The folders are those of part3_folder. For source "real", customer and dose_history are cut to the customers of the
    sample (weekly_doses stays whole: it is the population). With ``customer_ids`` (one part of the customers of a long run, or
    the customers of the Monte Carlo runs), every table with a customer_id column is filtered to those customers while it is read
    and the candidates to the spells of those customers; the other tables (regimen, calendar_week, vaccine_disease) are small and
    read whole. ``weekly_doses=False`` skips the population's weekly counts, which only the demand tables use.
    "sample_scale" is always computed from every customer of the customer table, whatever ``customer_ids`` is.
    Output: (dict of tables with the extra key "sample_scale", label of what was read). A missing file raises FileNotFoundError naming it.
    Example: load_tables("real", 50000, customer_ids=["K01", "K02"]) reads about 2 customers' rows of every customer table.
    """
    import re

    from schedpred import config

    base, part3, label = part3_folder(source, sample)
    by_customer = None if customer_ids is None else [("customer_id", "in", sorted(map(str, customer_ids)))]
    customer_tables = {"customer", "dose_history", "visits", "spells"}
    tables = {}
    for name in PART2_TABLES:
        if name == "weekly_doses" and not weekly_doses:
            continue
        tables[name] = read_table(base, name, filters=by_customer) if by_customer and name in customer_tables else read_table(base, name)
    for name in PART3_TABLES:
        if name == "candidates" and by_customer:
            continue
        tables[name] = read_table(part3, name, filters=by_customer) if by_customer and name in customer_tables else read_table(part3, name)
    if by_customer:  # the candidates have no customer_id: they are kept by the spells of the customers
        tables["candidates"] = read_table(part3, "candidates", filters=[("spell_id", "in", sorted(tables["spells"].spell_id.astype(str)))])
    full_vd = base / "vaccine_disease.parquet"
    tables["vaccine_disease_full"] = read_table(base, "vaccine_disease") if full_vd.exists() else tables["vaccine_disease"]
    tables["sample_scale"] = 1.0  # customers in the full sample / customers drawn into the sample folder (500,000 / 20,000 = 25); demand sums are multiplied by it
    if source == "real":
        keep = set(tables["spells"].customer_id)
        # the sample folder was drawn from the full customer table: scale = customers of the full sample / customers drawn
        # (500,000 / 20,000 = 25), not the customers that happen to have a waiting spell
        match = re.search(r"part3_sample_(\d+)", part3.name)
        drawn = int(match.group(1)) if match else config.SAMPLE_TOTAL if part3 == base else len(keep)
        every = tables["customer"] if by_customer is None else pd.read_parquet(base / "customer.parquet", columns=["customer_id"])
        tables["sample_scale"] = every.customer_id.nunique() / drawn
        for name in ("customer", "dose_history"):
            tables[name] = tables[name][tables[name].customer_id.isin(keep)].reset_index(drop=True)
    return tables, label


def missed_doses_by_age(truth: pd.DataFrame, given: pd.DataFrame, true_doses: pd.DataFrame) -> pd.DataFrame:
    """Share of the true doses of the first visit that are not in the candidate list, by age group.

    The main candidate-level recall counts these doses as missed; this table shows where they concentrate (mostly
    young children), because they bias the group comparisons. Input: truth (for age_bin), the candidates given, all
    true doses. Output: DataFrame age_bin, n_true_doses, n_candidates, share_missed.
    Example: age group 0-1m with 50 true doses of which 30 are candidates: share_missed 0.4.
    """
    age = truth.drop_duplicates("customer_id").set_index("customer_id").age_bin
    t = true_doses.assign(age_bin=true_doses.customer_id.map(age).fillna("unknown"))
    g = given.drop_duplicates(["customer_id", "candidate_id"])
    g = g.assign(age_bin=g.customer_id.map(age).fillna("unknown"))
    n_true = t.groupby("age_bin").size().rename("n_true_doses")
    n_cand = g.groupby("age_bin").size().rename("n_candidates")
    out = pd.concat([n_true, n_cand], axis=1).fillna(0).reset_index()
    out["share_missed"] = 1.0 - out.n_candidates / out.n_true_doses
    return out


def compare_models(preds: dict, thresholds: dict, truth: pd.DataFrame, reference: str, n_resamples: int = BOOTSTRAP_RESAMPLES,
                   seed: int = 6140) -> pd.DataFrame:
    """Paired bootstrap of every model against one reference model, for AUC, Brier score and the micro F1 of the disease set.

    All models are scored on the same customers (``truth``) and every resample (inside each strata_id) is shared by all
    models, so a difference is a draw of the real difference. Metrics: ``auc_<t>d`` and ``brier_<t>d`` at each cut-off, and
    ``micro_f1`` of the first visit (customers with a true first visit, thresholds of each model as chosen on its held-out set).
    Input: {model name: NextVisitPrediction}, {model name: thresholds dict}, truth, the reference model name, resamples, seed.
    Output: DataFrame metric, model, kind ("model" or "difference to <reference>"), estimate, ci_low, ci_high (2.5 and 97.5
    percentiles). Example: row (auc_365d, hazard, "difference to bottom_up", -0.03, -0.04, -0.02): the hazard AUC is lower.
    """
    from schedpred import evaluation_bootstrap as boot
    from schedpred import evaluation_metrics as em

    names = list(preds)
    if reference not in preds:
        raise ValueError("the reference model must be one of the models")
    w = truth.sample_weight.to_numpy(float)
    time, event = truth.time_day.to_numpy(float), truth.event.to_numpy(int)
    g = em.censoring_survival(time, event, w)
    d0 = truth.days_waited_at_origin.to_numpy()
    strata = truth.strata_id.to_numpy()
    fns: dict[str, dict[str, object]] = {}
    for name in names:
        hazards = align(preds[name], truth)
        probs, _, _ = em.cumulative_probability(hazards, d0, np.array(AUC_CUTOFFS_DAYS))
        tp, fp, fn = _dose_counts(preds[name], truth, thresholds[name])
        funcs = {}
        for j, tcut in enumerate(AUC_CUTOFFS_DAYS):
            score = probs[:, j]
            case, control = (event == 1) & (time <= tcut), (time > tcut) | ((event == 0) & (time >= tcut))
            funcs[f"auc_{tcut}d"] = (lambda idx, s=score, c=case, k=control: em.time_dependent_auc(s[idx], c[idx], k[idx], w[idx]))
            funcs[f"brier_{tcut}d"] = (lambda idx, s=score, tc=tcut: em.brier_ipcw(s[idx], time[idx], event[idx], g, tc, w[idx]))
        funcs["micro_f1"] = lambda idx, a=tp, b=fp, c=fn: _micro_f1(a[idx], b[idx], c[idx], w[idx])
        fns[name] = funcs
    rows = []
    for metric in fns[reference]:
        table = boot.paired_bootstrap({n: fns[n][metric] for n in [reference] + [m for m in names if m != reference]}, strata,
                                      n_resamples, seed, reference)
        for r in table.itertuples():
            rows.append((metric, r.name, r.kind, r.estimate, r.ci_low, r.ci_high))
    return pd.DataFrame(rows, columns=["metric", "model", "kind", "estimate", "ci_low", "ci_high"])


def _micro_f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, w: np.ndarray) -> float:
    """Weighted micro F1 from per-customer counts of true positives, false positives and false negatives."""
    a, b, c = (tp * w).sum(), (fp * w).sum(), (fn * w).sum()
    return float(2 * a / (2 * a + b + c)) if 2 * a + b + c > 0 else float("nan")
