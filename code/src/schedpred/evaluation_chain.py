"""Chaining of predicted visits and weekly demand by Monte Carlo (module: evaluation; data contract 5.4 and 5.5).

A model exposes ``predict_next(states)``: for a list of customer states (``due_dates.CustomerState``) it returns a
``NextVisitPrediction`` (731 hazards and one probability per candidate dose). The driver here calls it, picks the
date and the doses of the next visit, calls ``due_dates.update_candidates`` to move the customer forward, and repeats:

- ``mode="median"`` (the point chain): one deterministic path: the date is the day on which the chance of a visit
  first reaches the level alpha (``visit_day_level``, at least 0.5, default 0.5: the median date). The dose
  probabilities are computed AT THE PREDICTED DAY (``predict_with_days``) when the model offers it, as in sample mode, and the
  doses are the candidates with probability at or above the threshold set (b) of the point chain (at least the most
  likely one). Used for the chain-step error and the dose sets of steps 1 to 3.
- ``mode="sample"`` (Monte Carlo): one random path: the date is drawn from the hazards; the dose probabilities are computed at
  the drawn day. With ``dose_choice="sample"`` (the default of ``monte_carlo_chains``) each DOSE is drawn once by its
  probability: the diseases are first combined into doses (``due_dates_products.combine_diseases_into_doses``: a 6-in-1
  dose is one dose with the mean probability of its diseases), so there is never half a dose and no threshold is used.
  ``dose_choice="threshold"`` keeps the doses at or above the threshold (not the Monte Carlo default). A chain stops
  when the next date is after the last observed day, when no visit is reached within two years, or after ``max_steps``.
A customer who does not reach the level within 730 days is NOT given day 731: the chain ends and the customer is
counted in ``n_no_date_by_step`` at EVERY step. Hazards count days since the last provider visit, so a customer who
already waited d0 days continues from d0.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from schedpred import config, due_dates
from schedpred.evaluation import (CHAIN_STEPS_DEMAND_MAX, CHAIN_STEPS_EVAL, HAZARD_DAYS, HORIZON_END, MONTE_CARLO_RUNS_PILOT,
                                  NextVisitPrediction)
from schedpred.evaluation_metrics import LAST_HAZARD_DAY, visit_day_at_level

CHAIN_COLUMNS = ("customer_id", "chain_step", "visit_date", "disease")
DEFAULT_DOSE_THRESHOLD = 0.5


def sample_next_visit_day(hazards: np.ndarray, days_waited: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw the next visit day since the last visit, given no visit up to ``days_waited``.

    Inverse transform: with u uniform, the visit is the first day j after d0 whose survival S(j) is at or below
    S(d0) * (1 - u). NaN when no such day exists up to day 730 (no visit within two years: the cell 731).
    Input: hazards (n, 731), days waited (n,), a numpy random generator. Output: float array (n,) of days.
    Example: hazard 1.0 on day 12 and d0 = 5 always gives day 12.
    """
    n = len(hazards)
    d0 = np.asarray(days_waited).astype(int)
    s = np.concatenate([np.ones((n, 1)), np.cumprod(1.0 - np.asarray(hazards, float), axis=1)[:, :LAST_HAZARD_DAY]], axis=1)
    s0 = s[np.arange(n), np.minimum(d0, LAST_HAZARD_DAY)][:, None]
    target = s0 * (1.0 - rng.random((n, 1)))
    hit = (s <= target + 1e-15) & (np.arange(LAST_HAZARD_DAY + 1)[None, :] > d0[:, None])
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    out = np.where(first >= 0, first, np.nan).astype(float)
    out[d0 > LAST_HAZARD_DAY] = np.nan
    return out


def threshold_function(table: pd.DataFrame | None, default: float = DEFAULT_DOSE_THRESHOLD) -> Callable:
    """Make ``threshold(state)`` from the thresholds of a model: a dict as in thresholds.json ("all" and age groups) or a table
    (columns age_bin, threshold; a row "(common)").

    The age group is the one of the customer at the day of the state. Groups not in the table use the common
    threshold; with no table the default is used. Example: age group "2-4y" -> its threshold, "65+" -> common.
    """
    from schedpred import groups

    if table is None:
        return lambda state: default
    if isinstance(table, dict):  # the thresholds.json of a model: "all" is the common threshold, other keys are age groups
        by_group = pd.Series({k: float(v) for k, v in table.items() if k != "all"}, dtype=float)
        common = float(table.get("all", default))
    else:
        by_group = table[table.age_bin != "(common)"].set_index("age_bin").threshold
        common = float(table[table.age_bin == "(common)"].threshold.iloc[0]) if (table.age_bin == "(common)").any() else default

    def threshold(state) -> float:
        grp = groups.age_bin(pd.Series([state.birth_date]), pd.Timestamp(state.step_date)).iloc[0]
        return float(by_group.get(grp, common)) if isinstance(grp, str) else common

    return threshold


def _pick_doses(probs: pd.DataFrame, dose_choice: str, threshold: float, rng: np.random.Generator,
                candidates: pd.DataFrame | None = None) -> list[str]:
    """Candidate ids of one customer given at the visit (see the module description).

    dose_choice "threshold": the candidates (diseases) with probability at or above the threshold. dose_choice "sample": the
    diseases are combined into doses (``combine_diseases_into_doses``, one 6-in-1 vial = one dose with the mean probability of
    its diseases) and each dose is drawn once by its probability, so a combination dose is given whole or not at all; needs
    the candidate table of the state. A visit gives at least one dose: when nothing is chosen the most likely one is taken.
    Example: a dose of two diseases with probabilities 0.9 and 0.5 is drawn with probability 0.7 and gives both or none.
    """
    per = probs.drop_duplicates("candidate_id")
    if per.empty:
        return []
    if dose_choice == "sample":
        from schedpred.due_dates_products import combine_diseases_into_doses

        cand = candidates if candidates is not None else per[["candidate_id"]]
        if "candidate_kind" not in cand or "reference_dose_id" not in cand:  # a state without the columns: one dose per candidate
            cand = cand[["candidate_id"]].assign(candidate_kind="new_disease", reference_dose_id=cand.candidate_id,
                                                 product_id=range(len(cand)), regimen_id=0)
        doses = combine_diseases_into_doses(per[["customer_id", "candidate_id", "disease", "prob"]], cand, threshold=0.0)
        draw = doses[rng.random(len(doses)) < doses.prob.to_numpy()]
        if draw.empty:
            draw = doses.sort_values("prob", ascending=False).head(1)
        diseases = {d for tup in draw.diseases for d in tup}
        return list(per[per.disease.isin(diseases)].candidate_id)
    chosen = per[per.prob >= threshold]
    if chosen.empty:  # a visit gives at least one dose: take the most likely candidate
        chosen = per.sort_values("prob", ascending=False).head(1)
    return list(chosen.candidate_id)


def chain_states(states: list, predict_next: Callable, regimen: pd.DataFrame, max_steps: int, mode: str = "median",
                 horizon_end: pd.Timestamp = HORIZON_END, threshold=DEFAULT_DOSE_THRESHOLD,
                 rng: np.random.Generator | None = None, update_fn: Callable = due_dates.update_candidates,
                 first_prediction: NextVisitPrediction | None = None,
                 predict_with_days: Callable | None = None, dose_choice: str = "threshold",
                 keep_beyond_horizon: bool = True, visit_day_level: float = 0.5) -> tuple[pd.DataFrame, dict]:
    """Chain the next visits of every customer state, up to ``max_steps`` visits.

    Input: states at the origin; predict_next(states) -> NextVisitPrediction (customers in the order given);
    the regimen table; mode "median" (the point chain: the date is the first day on which the chance of a visit reaches
    ``visit_day_level`` alpha, default 0.5) or "sample"; the last observed day; the dose threshold (the threshold set (b) of the
    point chain, a number or a function of the state, see ``threshold_function``); dose_choice "threshold" (default) or "sample"
    (each dose drawn once by its probability, after combining diseases into doses); keep_beyond_horizon (default True): a predicted
    visit after the last observed day is kept in the table (it is scored as day C, never dropped) and its chain ends there (Monte
    Carlo passes False); a random generator (sample mode); update_fn (default the real update_candidates); first_prediction, the
    prediction at the origin when the caller already has it (saves a call in Monte Carlo runs); predict_with_days(states, days),
    optional: a second call that returns the dose probabilities AT THE PREDICTED DAY of each state (both modes).
    Output: (table with columns customer_id, chain_step, visit_date, disease, one row per disease of each given
    candidate; counts: n_customers, n_no_date_step1 (no predicted visit within two years at step 1), n_no_date_by_step (the
    same count at EVERY step, a dict step -> customers who leave the chain there), n_hit_step_cap (chains still going after
    max_steps), n_stopped_at_horizon, visit_day_level).
    Example: one customer, hazard 1.0 on day 12 and last visit 2025-10-10 (d0 = 21): the next date is 2025-10-22.
    """
    if mode not in ("median", "sample"):
        raise ValueError("mode must be median or sample")
    rng = rng or np.random.default_rng(config.SEED)
    horizon_end = pd.Timestamp(horizon_end).normalize()
    rows = []
    counts = {"n_customers": len(states), "n_no_date_step1": 0, "n_no_date_by_step": {}, "n_hit_step_cap": 0,
              "n_stopped_at_horizon": 0, "visit_day_level": visit_day_level}
    active = list(states)
    for step in range(1, max_steps + 1):
        if not active:
            break
        pred = first_prediction if (step == 1 and first_prediction is not None) else predict_next(active)
        pos = {c: i for i, c in enumerate(pred.customer_ids)}
        order = np.array([pos[s.customer_id] for s in active])
        haz = pred.hazards[order]
        d0 = np.array([s.days_waited for s in active])
        days = visit_day_at_level(haz, d0, visit_day_level) + d0 if mode == "median" else sample_next_visit_day(haz, d0, rng)
        dated = []  # (state, day since the last provider visit, date) of the customers whose next visit falls inside the horizon
        for s, day in zip(active, days):
            if np.isnan(day):  # no predicted visit within two years: no day 731, the customer leaves the chain
                counts["n_no_date_step1"] += step == 1
                counts["n_no_date_by_step"][step] = counts["n_no_date_by_step"].get(step, 0) + 1
                continue
            date = s.last_provider_visit + pd.Timedelta(days=int(day))
            beyond = date > horizon_end
            if beyond:
                counts["n_stopped_at_horizon"] += 1
                if not keep_beyond_horizon:
                    continue
            dated.append((s, int(day), max(date, s.step_date), beyond))  # a date before the state's day cannot happen after d0; guard anyway
        dose_pred = pred
        if predict_with_days is not None and dated:
            # the dose probabilities are computed AT THE PREDICTED DAY (in both modes), so the dose set fits the date (example: a
            # dose 0.2 at the step start and 0.8 on its due date)
            dose_pred = predict_with_days([d[0] for d in dated], np.array([d[1] for d in dated]))
        by_customer = {k: g for k, g in dose_pred.dose_probs.groupby("customer_id")}
        next_active = []
        for s, _day, date, beyond in dated:
            probs = by_customer.get(s.customer_id, pd.DataFrame(columns=["candidate_id", "prob", "disease"]))
            ids = _pick_doses(probs, dose_choice, threshold(s) if callable(threshold) else threshold, rng, s.candidates)
            if not ids:  # a predicted visit with no candidate dose: the date is kept (one row, no disease) and the chain ends
                rows.append((s.customer_id, step, date, None))
                continue
            diseases = sorted(set(s.candidates[s.candidates.candidate_id.isin(ids)].disease))
            rows += [(s.customer_id, step, date, d) for d in diseases]
            if beyond:  # a predicted visit after the last observed day is kept (it is scored as day C) but the chain ends here
                continue
            next_active.append(update_fn(s, date, ids, regimen, "provider"))
        active = next_active
    counts["n_hit_step_cap"] = len(active)
    return pd.DataFrame(rows, columns=list(CHAIN_COLUMNS)), counts


def tune_predicted_day_thresholds(states: list, predict_next: Callable, held: pd.DataFrame, visit_day_level: float = 0.5,
                                  predict_with_days: Callable | None = None) -> tuple[pd.DataFrame, float, dict]:
    """Threshold set (b): the dose thresholds of the point chain, tuned AT THE PREDICTED DAY on the dev customers.

    Set (a) is tuned at the true visit date (``evaluation.select_dose_thresholds`` on the model's own held-out set) and is used only for the
    step 1 disease-set metrics. Set (b) is tuned here, with the same rule (``select_dose_thresholds``), but on the dose probabilities
    computed at the day predicted by the level alpha, as the point chain uses them; it therefore depends on alpha: tune it
    separately for each alpha. The main run reuses it and does not tune again.
    Input: the states of the dev customers at the origin; predict_next; ``held`` (customer_id, age_bin, diseases_1, sample_weight: the true
    disease set of the first visit); the level alpha; predict_with_days(states, days) (the dose probabilities at the predicted day; without
    it the probabilities of the first call are used). Customers with no predicted visit within two years are left out and counted.
    Output: (table age_bin, n_positive_doses, n_customers, threshold, uses_common_threshold; the common threshold; counts).
    Example: alpha 0.5 and alpha 0.7 can give two different tables for the same model.
    """
    from schedpred import evaluation

    pred = predict_next(list(states))
    pos = {c: i for i, c in enumerate(pred.customer_ids)}
    order = np.array([pos[s.customer_id] for s in states])
    d0 = np.array([s.days_waited for s in states])
    days = visit_day_at_level(pred.hazards[order], d0, visit_day_level) + d0
    dated = [(s, int(d)) for s, d in zip(states, days) if not np.isnan(d)]
    counts = {"n_dev_customers": len(states), "n_no_date": len(states) - len(dated), "visit_day_level": visit_day_level}
    dose_pred = predict_with_days([d[0] for d in dated], np.array([d[1] for d in dated])) if (predict_with_days and dated) else pred
    keep = {d[0].customer_id for d in dated}
    held = held[held.customer_id.isin(keep)]
    probs = dose_pred.dose_probs[dose_pred.dose_probs.customer_id.isin(keep)]
    table, common = evaluation.select_dose_thresholds(held, probs[["customer_id", "candidate_id", "disease", "prob"]])
    return table, common, counts


def thresholds_as_dict(table: pd.DataFrame, common: float) -> dict:
    """The thresholds of ``tune_predicted_day_thresholds`` as the dict of a thresholds.json: "all" is the common threshold and every age group
    that has its own threshold is a key (a group that uses the common one is left out). Example: {"all": 0.4, "0-3m": 0.35}."""
    own = table[~table.uses_common_threshold]
    return {"all": float(common), **{str(a): float(t) for a, t in zip(own.age_bin, own.threshold)}}


def monte_carlo_chains(states: list, predict_next: Callable, regimen: pd.DataFrame, n_runs: int = MONTE_CARLO_RUNS_PILOT,
                       horizon_end: pd.Timestamp = HORIZON_END, max_steps: int = CHAIN_STEPS_DEMAND_MAX, seed: int = config.SEED,
                       update_fn: Callable = due_dates.update_candidates, model: str = "model",
                       predict_with_days: Callable | None = None, first_run: int = 1,
                       threshold=DEFAULT_DOSE_THRESHOLD, dose_choice: str = "sample") -> tuple[pd.DataFrame, dict]:
    """K random chains per customer to the last observed day; the table of clause 5.4 (chain_samples).

    The prediction at the origin is computed once and shared by all runs. Each run has its own generator made from
    the seed and the run number, so a run can be repeated. Output: (DataFrame model, sample_k, customer_id,
    chain_step, visit_date, disease; counts summed over the runs, with n_runs).
    Monte Carlo draws per DOSE (dose_choice "sample", the default): no threshold. The runs are numbered from ``first_run`` (default 1), so runs can be shared by several processes and put together
    later. Example: n_runs = 20 gives sample_k from 1 to 20; first_run = 6 and n_runs = 5 gives 6 to 10.
    """
    first = predict_next(list(states))
    parts, total = [], {"n_runs": n_runs, "n_customers": len(states), "n_no_date_step1": 0, "n_no_date_by_step": {},
                        "n_hit_step_cap": 0, "n_stopped_at_horizon": 0}
    for k in range(first_run, first_run + n_runs):
        table, c = chain_states(list(states), predict_next, regimen, max_steps, "sample", horizon_end,
                                rng=np.random.default_rng([seed, k]), update_fn=update_fn, first_prediction=first,
                                predict_with_days=predict_with_days, threshold=threshold, dose_choice=dose_choice,
                                keep_beyond_horizon=False)
        parts.append(table.assign(sample_k=k))
        for key in ("n_no_date_step1", "n_hit_step_cap", "n_stopped_at_horizon"):
            total[key] += c[key]
        for step, n in c["n_no_date_by_step"].items():
            total["n_no_date_by_step"][step] = total["n_no_date_by_step"].get(step, 0) + n
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "model", model)
    return out[["model", "sample_k", "customer_id", "chain_step", "visit_date", "disease"]], total


def weekly_demand_by_run(chain_samples: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """Doses per run, disease and week (Monday), each chained dose times the customer weight.

    A chain row is one disease of one visit, so a combination vaccine counts once for each disease. Input:
    chain_samples (clause 5.4), weights indexed by customer_id. Output: sample_k, disease, week_start, doses.
    Example: a visit on Wednesday 2025-11-05 with flu and weight 14.38 adds 14.38 to the week of 2025-11-03.
    """
    c = chain_samples.copy()
    c["week_start"] = pd.to_datetime(c.visit_date) - pd.to_timedelta(pd.to_datetime(c.visit_date).dt.day_of_week, unit="D")
    c["doses"] = c.customer_id.map(weights)
    return c.groupby(["sample_k", "disease", "week_start"], as_index=False).doses.sum()


def weekly_demand(runs: pd.DataFrame, n_runs: int) -> pd.DataFrame:
    """Forecast = mean over the K runs (runs without a dose in a week count as 0), with the 10th and 90th percentiles.

    Output: disease, week_start, doses (mean), p10, p90. Example: runs of 1,180 and 1,220 give 1,200.
    """
    full = runs.pivot_table(index=["disease", "week_start"], columns="sample_k", values="doses", fill_value=0.0)
    full = full.reindex(columns=range(1, n_runs + 1), fill_value=0.0)
    arr = full.to_numpy()
    out = full.index.to_frame(index=False)
    out["doses"] = arr.mean(axis=1)
    out["p10"] = np.percentile(arr, 10, axis=1)
    out["p90"] = np.percentile(arr, 90, axis=1)
    return out


def wape_standard_error(runs: pd.DataFrame, actual: pd.DataFrame, n_runs: int) -> dict:
    """WAPE of each run against the actual weekly doses, its mean and the standard error of the mean over the K runs.

    The standard error is std / sqrt(K). If it exceeds 0.5 percentage points (0.005) K should be raised.
    Input: runs (``weekly_demand_by_run``), actual (disease, week_start, doses), K. Output: dict with wape_runs,
    wape_mean, standard_error, k_is_enough.
    Example: run WAPEs 0.30, 0.32, 0.31, 0.29: mean 0.305, standard deviation 0.0129, standard error 0.0129 / 2 = 0.0065.
    """
    from schedpred import evaluation_metrics as em

    values = []
    for k in range(1, n_runs + 1):
        r = runs[runs.sample_k == k][["disease", "week_start", "doses"]]
        both = r.merge(actual, on=["disease", "week_start"], how="outer", suffixes=("_f", "_a")).fillna(0.0)
        values.append(em.wape(both.doses_a, both.doses_f))
    v = np.array(values)
    se = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
    return {"wape_runs": v, "wape_mean": float(v.mean()), "standard_error": se, "k_is_enough": bool(se <= 0.005)}


def evaluate_chain_paths(chain: pd.DataFrame, truth: pd.DataFrame, origin: pd.Timestamp, steps: int = CHAIN_STEPS_EVAL) -> dict[str, pd.DataFrame]:
    """Chain-step error and dose-set scores for chain steps 1 to ``steps`` of the median path.

    Truth: the k-th provider visit after the origin (days and diseases, from ``evaluation_truth.build_truth``).
    Per step: the censored error of the date (``evaluation_metrics.chain_step_errors``) over all customers, with the
    counts of customers without a predicted date, and the micro and macro scores and exact match of the disease set
    on customers with a predicted and a true visit k. Output: {"chain_steps": ..., "chain_dose_sets": ...}.
    """
    from schedpred import evaluation_metrics as em

    origin = pd.Timestamp(origin).normalize()
    c = chain.assign(day=(pd.to_datetime(chain.visit_date) - origin).dt.days)
    w = truth.sample_weight.to_numpy(float)
    rows, dose_rows = [], []
    for k in range(1, steps + 1):
        ck = c[c.chain_step == k]
        day = truth.customer_id.map(ck.groupby("customer_id").day.first()).to_numpy(float)
        sets = ck.groupby("customer_id").disease.agg(lambda s: set(s.dropna()))  # a visit with no dose is an empty set
        out = em.chain_step_errors(day, truth[f"visit_day_{k}"].to_numpy(), weight=w)
        rows.append({"chain_step": k, **out})
        both = truth[truth[f"visit_day_{k}"].notna() & truth.customer_id.isin(sets.index)]
        if len(both):
            prf = em.precision_recall_f1([sets[i] for i in both.customer_id], [set(x or ()) for x in both[f"diseases_{k}"]], both.sample_weight.to_numpy(float))
            prf["exact_set_match"] = em.exact_set_match([sets[i] for i in both.customer_id], [set(x or ()) for x in both[f"diseases_{k}"]], both.sample_weight.to_numpy(float))
            dose_rows.append({"chain_step": k, "n_visits_scored": len(both), **prf})
    return {"chain_steps": pd.DataFrame(rows), "chain_dose_sets": pd.DataFrame(dose_rows)}


def wape_by_horizon(runs: pd.DataFrame, actual: pd.DataFrame, n_runs: int, origin: pd.Timestamp, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """WAPE of the weekly demand for the first 3, 6, 9 and 12 months, from the Monte Carlo runs.

    The forecast is the mean over the K runs (``weekly_demand``); ``extra`` (disease, week_start, doses) is added to
    every run, for example the doses of new customers from the bottom-up baseline. Reported per horizon: the WAPE of the
    mean forecast (main number), the mean of the K run WAPEs, their standard error (std / sqrt(K)) and whether it is at
    most 0.005 (0.5 percentage points), so K is enough.
    Output: DataFrame horizon_months, n_weeks, wape_mean_forecast, wape_run_mean, standard_error, k_is_enough.
    """
    from schedpred import evaluation_metrics as em

    origin = pd.Timestamp(origin).normalize()
    base = runs.copy()
    if extra is not None:
        add = pd.concat([extra.assign(sample_k=k) for k in range(1, n_runs + 1)], ignore_index=True)
        base = pd.concat([base, add], ignore_index=True).groupby(["sample_k", "disease", "week_start"], as_index=False).doses.sum()
    rows = []
    for months in (3, 6, 9, 12):
        end = origin + pd.DateOffset(months=months)
        sel = lambda d: d[(d.week_start > origin) & (d.week_start <= end)]
        r, a = sel(base), sel(actual)
        mean_forecast = weekly_demand(r, n_runs)[["disease", "week_start", "doses"]]
        both = mean_forecast.merge(a, on=["disease", "week_start"], how="outer", suffixes=("_f", "_a")).fillna(0.0)
        per_run = []
        for k in range(1, n_runs + 1):
            b = r[r.sample_k == k][["disease", "week_start", "doses"]].merge(a, on=["disease", "week_start"], how="outer", suffixes=("_f", "_a")).fillna(0.0)
            per_run.append(em.wape(b.doses_a, b.doses_f))
        v = np.array(per_run)
        se = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
        rows.append({"horizon_months": months, "n_weeks": int(a.week_start.nunique()), "wape_mean_forecast": em.wape(both.doses_a, both.doses_f),
                     "wape_run_mean": float(v.mean()), "standard_error": se, "k_is_enough": bool(se <= 0.005)})
    return pd.DataFrame(rows)
