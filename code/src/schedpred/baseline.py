"""The two simple baselines (module: baseline).

Top-down (seasonal naive): the forecast of weekly doses of a disease is the value in the week of the previous
Lunar New Year (Tet) cycle that has the same number of weeks from Tet. The reference week must end on or
before the forecast origin; otherwise the cycle before is used.

Bottom-up: every candidate dose of a customer is expected on its due date plus the delay seen in the training
window for that dose (a Kaplan-Meier curve censored at the origin). The chance of a visit on each day since the
last visit follows from the curves of all candidates of the customer; the dose probability is the share of such
doses given within 365 days after the due date (not the chance that the dose is given at the next visit).
Weekly demand adds three components: doses of customers in progress, regimens started by existing customers,
and first-time and returning customers. Inputs come from preprocess_baseline.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from schedpred import groups, preprocess_baseline as pb
from schedpred.evaluation import HAZARD_DAYS, NextVisitPrediction

MIN_CURVE = 1e-12  # floor of a survival value before the logarithm


def top_down_forecast(weekly_totals: pd.DataFrame, calendar_week: pd.DataFrame, target_weeks, origin: pd.Timestamp) -> pd.DataFrame:
    """Weekly doses per disease for ``target_weeks``, as in the same week of the previous Tet cycle.

    Input: weekly_totals from ``preprocess_baseline.weekly_totals_by_tet_offset`` (only weeks ended by the
    origin); calendar_week; the Monday dates to forecast; the origin. A target week with Tet year Y and
    weeks_to_tet k takes the week with year Y-1 and the same k; if that week ends after the origin it takes Y-2,
    and so on. A disease with no row in the reference week gets 0 (no doses were recorded). A target week
    with no reference week inside the data raises ValueError, never a guess.
    Output: DataFrame disease, week_start, forecast, reference_week_start.
    Example: the week of 2026-02-23 (+1 week from Tet 2026) takes the week of 2025-02-03 (+1 week from Tet 2025).
    """
    origin = pd.Timestamp(origin).normalize()
    cal = calendar_week[["week_start", "weeks_to_tet", "tet_date"]].assign(
        week_start=lambda d: pd.to_datetime(d.week_start), cycle=lambda d: pd.to_datetime(d.tet_date).dt.year)
    by_key = cal.set_index(["cycle", "weeks_to_tet"]).week_start
    first_week = weekly_totals.week_start.min()
    diseases = sorted(weekly_totals.disease.unique())
    lookup = weekly_totals.set_index(["disease", "week_start"]).doses
    rows = []
    for week in pd.to_datetime(list(target_weeks)):
        target = cal[cal.week_start == week]
        if target.empty:
            raise ValueError(f"week {week.date()} is not in calendar_week")
        cycle, k = int(target.cycle.iloc[0]), int(target.weeks_to_tet.iloc[0])
        ref = None
        for back in range(1, 6):
            cand = by_key.get((cycle - back, k))
            if cand is None or cand < first_week:
                continue
            if cand + pd.Timedelta(days=6) <= origin:
                ref = cand
                break
        if ref is None:
            raise ValueError(f"no reference week for {week.date()} (Tet cycle {cycle}, {k} weeks from Tet) ending by {origin.date()}")
        for d in diseases:
            rows.append((d, week, float(lookup.get((d, ref), 0.0)), ref))
    return pd.DataFrame(rows, columns=["disease", "week_start", "forecast", "reference_week_start"])


def _group_rates(cands: pd.DataFrame, rates: pd.DataFrame) -> np.ndarray:
    """Completion rate of each candidate row from its group, then its regimen dose, then all doses."""
    key = ["regimen_id", "dose_no", "age_bin", "customer_type"]
    merged = cands[key].merge(rates[key + ["rate"]], on=key, how="left")["rate"].to_numpy(float)
    reg = rates.groupby(["regimen_id", "dose_no"]).apply(lambda g: np.average(g.rate, weights=g.n), include_groups=False).rename("r")
    fallback = cands[["regimen_id", "dose_no"]].merge(reg.reset_index(), on=["regimen_id", "dose_no"], how="left")["r"].to_numpy(float)
    overall = float(np.average(rates.rate, weights=rates.n))
    return np.where(~np.isnan(merged), merged, np.where(~np.isnan(fallback), fallback, overall))


def _candidate_frame(candidates: pd.DataFrame, spells: pd.DataFrame, customer: pd.DataFrame, origin: pd.Timestamp,
                     fallback_date: str = "origin") -> pd.DataFrame:
    """Candidate rows of the given spells with the age group and the customer type of each candidate.

    The age group is the one at the due date; the customer type is taken at min(due date, origin), so a package bought after
    the origin never leaks in. A candidate with no due date uses ``fallback_date``: "origin" (test spells) or "start" (the
    start of its spell). Input: candidates, spells (spell_id, customer_id, start_date), customer, origin.
    """
    origin = pd.Timestamp(origin).normalize()
    te = spells[[col for col in ("spell_id", "customer_id", "start_date") if col in spells.columns]]
    c = candidates.merge(te, on="spell_id").copy()
    c["due_date"] = pd.to_datetime(c.due_date)
    cust = customer.drop_duplicates("customer_id").set_index("customer_id")
    at = c.due_date.fillna(pd.to_datetime(c.start_date)) if fallback_date == "start" else c.due_date.fillna(origin)
    at = at.reset_index(drop=True)
    typed_at = at.where(at < origin, origin)  # never after the origin
    c["age_bin"] = groups.age_bin(pd.to_datetime(c.customer_id.map(cust.birth_date)).reset_index(drop=True), at).to_numpy()
    c["customer_type"] = groups.customer_type_at(c.customer_id.map(cust.first_package_date).reset_index(drop=True),
                                                 c.customer_id.map(cust.first_single_date).reset_index(drop=True), typed_at).to_numpy()
    return c


def _test_candidates(candidates: pd.DataFrame, spells: pd.DataFrame, customer: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Candidates of the test spells (open at the origin) with the age group and customer type."""
    return _candidate_frame(candidates, spells[spells.split.eq("test")], customer, origin, "origin")


def baseline_thresholds(candidates: pd.DataFrame, spells: pd.DataFrame, customer: pd.DataFrame, origin: pd.Timestamp,
                        train_start: pd.Timestamp) -> tuple[dict, pd.DataFrame]:
    """Dose thresholds of the bottom-up baseline, chosen on the held-out customers of the training period.

    The held-out customers are the same as for the hazard model and the Transformer (``hazard_inputs.hazard_is_validation_customer``,
    share 0.15, the seed of that module). The completion rates are fitted on the other customers only; for each held-out
    customer the earliest training spell that ended with a visit is used (the same unit as ``hazard.held_out_frames``): its
    candidate doses with the baseline probability, the true set being the diseases of the doses with is_given_at_next_visit = 1. Then the shared
    rule ``evaluation.select_dose_thresholds`` picks the thresholds. The test-year predictions use rates fitted on all training
    customers; these thresholds are only for choosing the cut.
    Output: (thresholds as in thresholds.json: "all" and the age groups with their own threshold; the table of the rule).
    """
    origin = pd.Timestamp(origin).normalize()
    held_ids = _held_out_ids(spells, origin)
    fit_spells = spells[~spells.customer_id.isin(held_ids)]
    timing, _ = pb.dose_timing(candidates, fit_spells, customer, origin, train_start)
    c, ended = held_out_candidates(candidates, spells, customer, origin)
    return thresholds_from_held_out(c, ended, pb.completion_rates(timing))


def _held_out_ids(spells: pd.DataFrame, origin: pd.Timestamp) -> set:
    """The held-out customers among those with a training spell that ended by the origin (a seeded hash of each id)."""
    from schedpred import hazard_inputs as ph

    tr = spells[spells.split.eq("train") & (pd.to_datetime(spells.end_date) <= origin)]
    ids = pd.Series(tr.customer_id.unique())
    return set(ids[ph.hazard_is_validation_customer(ids, seed=ph.HAZARD_VALIDATION_CUSTOMER_SEED)])


def held_out_candidates(candidates: pd.DataFrame, spells: pd.DataFrame, customer: pd.DataFrame,
                        origin: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The candidate rows of the earliest ended training spell of each held-out customer, and those spells.

    Each row depends only on its own customer, so the rows of separate groups of customers, stacked, are the rows of all of them.
    The age_bin of a candidate row is the age at its due date (it looks up the completion rate); the age_bin of a spell is the age
    at its start, the date of the prediction, and is the age group of the customer in the threshold rule.
    Output: (candidate rows with age_bin and customer_type; spells customer_id, spell_id, sample_weight, age_bin).
    Example: a customer born on 2018-03-01 whose held-out spell starts on 2024-05-10 is in age group 6-15y, although a candidate
    dose due on 2018-06-20 has age group 3-4m.
    """
    origin = pd.Timestamp(origin).normalize()
    tr = spells[spells.split.eq("train") & (pd.to_datetime(spells.end_date) <= origin)]
    held_ids = _held_out_ids(spells, origin)
    ended = tr[tr.customer_id.isin(held_ids) & tr.event.eq(1)].sort_values(["customer_id", "start_date"]).drop_duplicates("customer_id")
    c = _candidate_frame(candidates[candidates.spell_id.isin(ended.spell_id)], ended, customer, origin, "start")
    birth = customer.drop_duplicates("customer_id").set_index("customer_id").birth_date
    ended = ended[["customer_id", "spell_id", "sample_weight", "start_date"]].reset_index(drop=True)
    ended["age_bin"] = groups.age_bin(pd.to_datetime(ended.customer_id.map(birth)), pd.to_datetime(ended.start_date)).to_numpy()
    return c, ended.drop(columns="start_date")


def thresholds_from_held_out(c: pd.DataFrame, ended: pd.DataFrame, rates: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """The thresholds of ``baseline_thresholds`` from the held-out rows of ``held_out_candidates`` and the completion rates fitted
    without the held-out customers, through the shared rule ``evaluation.select_dose_thresholds``.
    """
    from schedpred import evaluation

    c = c.copy()
    c["prob"] = np.clip(_group_rates(c, rates), 0.0, 1.0)
    true_sets = c[c.is_given_at_next_visit == 1].groupby("customer_id").disease.agg(lambda s: set(s))
    info = c.drop_duplicates("customer_id").set_index("customer_id")
    spell = ended.set_index("customer_id")
    # the age group at the start of the held-out spell, not the age at the due date of some candidate dose
    held = pd.DataFrame({"customer_id": info.index, "age_bin": spell.age_bin.reindex(info.index).to_numpy(),
                         "diseases_1": [true_sets.get(i, set()) for i in info.index],
                         "sample_weight": spell.sample_weight.reindex(info.index).to_numpy(float)})
    table, common = evaluation.select_dose_thresholds(held, c[["customer_id", "candidate_id", "disease", "prob"]])
    thresholds = {"all": float(common)}
    thresholds.update({str(r.age_bin): float(r.threshold) for r in table.itertuples() if not r.uses_common_threshold})
    return thresholds, table


def bottom_up_predict(candidates: pd.DataFrame, spells: pd.DataFrame, customer: pd.DataFrame, rates: pd.DataFrame,
                      curves: pd.DataFrame, fallback_hazard: np.ndarray, origin: pd.Timestamp) -> tuple[NextVisitPrediction, dict]:
    """Step 1 prediction of the bottom-up baseline for every customer with a test spell.

    Hazards: the chance that no candidate dose has arrived by day j since the last visit is the product of the
    survival curves of its candidates with a due date, each shifted to the dose's due day. A candidate with
    no due date (unknown interval) adds nothing to the timing but keeps its dose probability, and is counted.
    A customer with no candidate that has a due date gets the pooled hazard ``fallback_hazard``. Cell 731 is
    set to 1.0 so that the chance of that cell is the chance of no visit up to day 730.
    Input: test candidates, spells, customer, completion rates, delay curves, pooled hazard, origin.
    Output: (NextVisitPrediction; counts dict with n_customers, n_fallback_customers, n_candidates_without_due_date).
    Example: one candidate due on day 30 with 80% completion: hazards are near 0 before day -60 from it and the
    survival stays at 0.2 after day 395; a customer without candidates follows the pooled hazard.
    """
    origin = pd.Timestamp(origin).normalize()
    te = spells[spells.split.eq("test")].drop_duplicates("customer_id")
    c = _test_candidates(candidates, spells, customer, origin)
    return _bottom_up_core(te.customer_id.to_numpy(), c, rates, curves, fallback_hazard)


def _bottom_up_core(ids: np.ndarray, c: pd.DataFrame, rates: pd.DataFrame, curves: pd.DataFrame,
                    fallback_hazard: np.ndarray) -> tuple[NextVisitPrediction, dict]:
    """Hazards and dose probabilities from candidate rows (columns of the candidate table plus age_bin, customer_type)."""
    pos = pd.Series(np.arange(len(ids)), index=ids)
    c = c.copy()
    c["prob"] = np.clip(_group_rates(c, rates), 0.0, 1.0)
    dated = c[c.due_date.notna() & c.days_until_due_date.notna()].drop_duplicates(["customer_id", "candidate_id"])
    log_s = np.zeros((len(ids), HAZARD_DAYS - 1))
    days = np.arange(1, HAZARD_DAYS)  # days 1..730 since the last visit
    default = curves[curves.regimen_id.isna()].sort_values("offset_day").not_given.to_numpy()
    own = {k: g.sort_values("offset_day").not_given.to_numpy() for k, g in curves[curves.regimen_id.notna()].groupby(["regimen_id", "dose_no"])}
    for (reg, dose), g in dated.groupby(["regimen_id", "dose_no"]):
        curve = own.get((reg, dose), default)
        dtd = g.days_until_due_date.to_numpy(int)
        offset = np.clip(days[None, :] - dtd[:, None], -pb.EARLY_LIMIT_DAYS, pb.COMPLETION_DAYS) + pb.EARLY_LIMIT_DAYS
        np.add.at(log_s, pos.loc[g.customer_id].to_numpy(), np.log(np.maximum(curve[offset], MIN_CURVE)))
    survival = np.concatenate([np.ones((len(ids), 1)), np.exp(log_s)], axis=1)
    hazards = np.zeros((len(ids), HAZARD_DAYS))
    hazards[:, :-1] = 1.0 - survival[:, 1:] / survival[:, :-1]
    has_timing = np.zeros(len(ids), bool)
    has_timing[pos.loc[dated.customer_id.unique()].to_numpy()] = True
    hazards[~has_timing, :] = fallback_hazard[None, :]
    hazards = np.clip(hazards, 0.0, 1.0)
    hazards[:, -1] = 1.0
    dose_probs = c[["customer_id", "candidate_id", "disease", "prob"]].reset_index(drop=True)
    counts = {"n_customers": int(len(ids)), "n_fallback_customers": int((~has_timing).sum()),
              "n_candidates_without_due_date": int(c[c.due_date.isna()].drop_duplicates(["customer_id", "candidate_id"]).shape[0])}
    return NextVisitPrediction(ids, hazards, dose_probs), counts


def bottom_up_predict_next(states: list, rates: pd.DataFrame, curves: pd.DataFrame, fallback_hazard: np.ndarray) -> NextVisitPrediction:
    """``predict_next`` of the bottom-up baseline: the same prediction, built from customer states (clause 5.5).

    Used by the chaining driver: after a predicted visit the state has new candidates, and the baseline predicts again.
    Customer type is the one stored in the state (``static["customer_type_at_step_date"]``), age group is at the due date.
    Input: list of ``due_dates.CustomerState``, completion rates, delay curves, pooled hazard. Output: NextVisitPrediction.
    """
    frames = []
    for s in states:
        cand = s.candidates.copy()
        cand["customer_id"] = s.customer_id
        cand["due_date"] = pd.to_datetime(cand.due_date)
        cand["age_bin"] = groups.age_bin(pd.Series([s.birth_date] * len(cand)),
                                         cand.due_date.fillna(s.step_date).reset_index(drop=True)).to_numpy() if len(cand) else []
        cand["customer_type"] = s.static.get("customer_type_at_step_date", "none")
        frames.append(cand)
    c = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    ids = np.array([s.customer_id for s in states])
    return _bottom_up_core(ids, c, rates, curves, fallback_hazard)[0]


def new_customers_same_period_last_year(new_counts: pd.DataFrame, week_start: pd.Timestamp) -> pd.Series:
    """New and returning customers expected in one week: the count of the SAME MONTH OF THE PREVIOUS YEAR, spread over the days of the month.

    The forecast of a week uses the customers of the same period of the
    previous year, not an average over the training years. Input: new_counts (year, month, age_bin, kind, n) from
    ``preprocess_baseline.new_customer_counts`` and the Monday of the week. Output: Series age_bin -> customers in that week.
    Example: a week of March 2026 with 300 new customers of age group "0-3m" in March 2025 gives 300 * 7 / 31 = 67.7.
    """
    week_start = pd.Timestamp(week_start)
    same = new_counts[(new_counts.month == week_start.month) & (new_counts.year == week_start.year - 1)]
    return same.groupby("age_bin").n.sum() * 7 / week_start.days_in_month


def bottom_up_demand(candidates: pd.DataFrame, spells: pd.DataFrame, customer: pd.DataFrame, curves: pd.DataFrame,
                     start_rates: pd.DataFrame, new_counts: pd.DataFrame, first_diseases: pd.DataFrame,
                     regimen_diseases: pd.DataFrame, weeks, origin: pd.Timestamp, n_training_years: float) -> pd.DataFrame:
    """Weekly demand by disease from three components, for the Monday dates in ``weeks`` after the origin.

    1. Doses of customers in progress: for each regimen continuation (type b) with a due date, the chance that
       the dose is given in a week, given that it was not given by the origin, from the delay curve; times the
       customer weight.
    2. Regimens started by existing customers: customers with an open spell, by age group, times the monthly
       start rate of each regimen; the diseases come from regimen_diseases (regimen_id, disease).
    3. New and returning customers: average yearly count of the calendar month, spread over its weeks, times the
       typical diseases of a first visit by age group, times the mean customer weight. The count is the one of the same month of the
       PREVIOUS year (March 2026 uses March 2025), see ``new_customers_same_period_last_year``; n_training_years is no longer used.
    Output: DataFrame disease, week_start, existing_doses (1 and 2 together), new_customer_doses (3), doses (sum), and the
    separate columns component_1, component_2, component_3.
    """
    origin = pd.Timestamp(origin).normalize()
    comp1 = demand_component_1(candidates, spells, customer, curves, weeks, origin)
    at_risk = customers_at_risk_at_origin(spells, customer, origin)
    weight = customer.sample_weight
    return assemble_demand(comp1, at_risk, start_rates, new_counts, first_diseases, float(weight.sum()), int(weight.count()),
                           regimen_diseases, weeks)


def demand_component_1(candidates: pd.DataFrame, spells: pd.DataFrame, customer: pd.DataFrame, curves: pd.DataFrame, weeks,
                       origin: pd.Timestamp) -> pd.DataFrame:
    """Component 1 of ``bottom_up_demand`` (doses of customers in progress): columns disease, week_start, component_1.

    A sum over customers: the tables of separate groups of customers, stacked and summed by disease and week, give the table of
    all of them. Example: 3.2 doses of flu in a week from one group and 1.8 from another give 5.0.
    """
    origin = pd.Timestamp(origin).normalize()
    weeks = pd.to_datetime(list(weeks))
    c = _test_candidates(candidates, spells, customer, origin)
    w_of = spells[spells.split.eq("test")].drop_duplicates("customer_id").set_index("customer_id").sample_weight
    c = c[c.candidate_kind.eq("series_in_progress") & c.due_date.notna() & c.days_until_due_date.notna()]
    c = c.assign(sample_weight=c.customer_id.map(w_of))
    default = curves[curves.regimen_id.isna()].sort_values("offset_day").not_given.to_numpy()
    own = {k: g.sort_values("offset_day").not_given.to_numpy() for k, g in curves[curves.regimen_id.notna()].groupby(["regimen_id", "dose_no"])}
    rows1 = []
    for (reg, dose), g in c.groupby(["regimen_id", "dose_no"]):
        curve = own.get((reg, dose), default)
        due = g.due_date.to_numpy("datetime64[D]")
        for wk in weeks:
            lo = (wk.to_datetime64().astype("datetime64[D]") - due).astype(int)  # offset of the first day of the week
            a = np.clip(lo, -pb.EARLY_LIMIT_DAYS, pb.COMPLETION_DAYS + 1) + pb.EARLY_LIMIT_DAYS
            b = np.clip(lo + 7, -pb.EARLY_LIMIT_DAYS, pb.COMPLETION_DAYS + 1) + pb.EARLY_LIMIT_DAYS
            now = (np.datetime64(origin.date()) - due).astype(int)
            s_now = curve[np.clip(now, -pb.EARLY_LIMIT_DAYS, pb.COMPLETION_DAYS) + pb.EARLY_LIMIT_DAYS]
            ext = np.append(curve, curve[-1])
            mass = (ext[a] - ext[b]) / np.maximum(s_now, MIN_CURVE)
            rows1.append(pd.DataFrame({"disease": g.disease.to_numpy(), "week_start": wk, "doses": mass * g.sample_weight.to_numpy()}))
    return pd.concat(rows1).groupby(["disease", "week_start"], as_index=False).doses.sum().rename(columns={"doses": "component_1"}) if rows1 else pd.DataFrame(columns=["disease", "week_start", "component_1"])


def customers_at_risk_at_origin(spells: pd.DataFrame, customer: pd.DataFrame, origin: pd.Timestamp) -> pd.Series:
    """Weight of the customers with a test spell by age group at the origin (the population of component 2): Series age_bin -> weight.

    A sum over customers, like ``demand_component_1``.
    """
    origin = pd.Timestamp(origin).normalize()
    open_ = spells[spells.split.eq("test")].drop_duplicates("customer_id")
    cust = customer.drop_duplicates("customer_id").set_index("customer_id")
    age = groups.age_bin(pd.to_datetime(open_.customer_id.map(cust.birth_date)).reset_index(drop=True), origin).to_numpy()
    return pd.DataFrame({"age_bin": age, "sample_weight": open_.sample_weight.to_numpy()}).groupby("age_bin", dropna=False).sample_weight.sum()


def assemble_demand(comp1: pd.DataFrame, at_risk: pd.Series, start_rates: pd.DataFrame, new_counts: pd.DataFrame,
                    first_diseases: pd.DataFrame, weight_sum: float, weight_count: int, regimen_diseases: pd.DataFrame, weeks) -> pd.DataFrame:
    """Components 2 and 3 of ``bottom_up_demand`` and the output table, from component 1 and the totals over every customer.

    ``weight_sum`` and ``weight_count`` give the mean customer weight of component 3 (sum over count, as a mean that skips empty
    weights). Output: the table of ``bottom_up_demand``.
    """
    weeks = pd.to_datetime(list(weeks))
    rows2 = []
    for wk in weeks:
        r = start_rates[start_rates.month == wk.month].merge(at_risk.rename("n_pop").reset_index(), on="age_bin")
        r = r.merge(regimen_diseases, on="regimen_id")
        # rate is per customer-month at risk; one week is 7 of the days of its month
        r["doses"] = r.rate * r.n_pop * 7 / wk.days_in_month
        rows2.append(r.groupby("disease", as_index=False).doses.sum().assign(week_start=wk))
    comp2 = pd.concat(rows2).rename(columns={"doses": "component_2"}) if rows2 else pd.DataFrame(columns=["disease", "week_start", "component_2"])

    mean_weight = weight_sum / weight_count if weight_count else float("nan")
    rows3 = []
    for wk in weeks:
        n = new_customers_same_period_last_year(new_counts, wk)
        s = first_diseases.merge(n.rename("n_new").reset_index(), on="age_bin")
        s["doses"] = s.n_new * s.share * mean_weight
        rows3.append(s.groupby("disease", as_index=False).doses.sum().assign(week_start=wk))
    comp3 = pd.concat(rows3).rename(columns={"doses": "component_3"}) if rows3 else pd.DataFrame(columns=["disease", "week_start", "component_3"])
    out = comp1.merge(comp2, on=["disease", "week_start"], how="outer").merge(comp3, on=["disease", "week_start"], how="outer").fillna(0.0)
    out["existing_doses"] = out.component_1 + out.component_2
    out["new_customer_doses"] = out.component_3
    out["doses"] = out.existing_doses + out.component_3
    return out.sort_values(["disease", "week_start"]).reset_index(drop=True)


def write_baseline_run(run_dir, name: str, prediction: NextVisitPrediction | None, demand: pd.DataFrame | None,
                       origin: pd.Timestamp, days_waited: np.ndarray | None = None) -> dict:
    """Write the baseline outputs into ``<run_dir>/predictions/`` in the format of clauses 5.2 and 5.3.

    next_visit.parquet (model, customer_id, origin, chain_step 1, days_waited_at_origin, hazard_001..731),
    dose_probs.parquet (model, customer_id, origin, chain_step, candidate_id, disease, prob, predicted) and
    demand_weekly.csv. ``predicted`` is left empty here: the dose threshold is chosen in the evaluation.
    Output: dict of written paths. Example: write_baseline_run(folder, "bottom_up", pred, demand, origin, d0).
    """
    from pathlib import Path

    out = Path(run_dir) / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    if prediction is not None:
        hz = pd.DataFrame(prediction.hazards, columns=[f"hazard_{j:03d}" for j in range(1, HAZARD_DAYS + 1)])
        head = pd.DataFrame({"model": name, "customer_id": prediction.customer_ids, "origin": pd.Timestamp(origin),
                             "chain_step": 1, "days_waited_at_origin": days_waited if days_waited is not None else pd.NA})
        pd.concat([head, hz], axis=1).to_parquet(out / "next_visit.parquet", index=False)
        dp = prediction.dose_probs.assign(model=name, origin=pd.Timestamp(origin), chain_step=1, predicted=pd.NA)
        dp[["model", "customer_id", "origin", "chain_step", "candidate_id", "disease", "prob", "predicted"]].to_parquet(
            out / "dose_probs.parquet", index=False)
        paths["next_visit"], paths["dose_probs"] = out / "next_visit.parquet", out / "dose_probs.parquet"
    if demand is not None:
        demand.assign(model=name).to_csv(out / "demand_weekly.csv", index=False)
        paths["demand"] = out / "demand_weekly.csv"
    return paths


def run_baselines(tables: dict, out_root, origin: pd.Timestamp, train_start: pd.Timestamp, data_end: pd.Timestamp,
                  run_name_prefix: str) -> dict:
    """Build both baselines from the part 2 and part 3 tables and write their run folders.

    Input: tables with weekly_doses, calendar_week, candidates, spells, visits, vaccine_disease, customer,
    dose_history, regimen; the results folder; origin, training start and last observed day (explicit); a prefix
    for the run folder names (for example "2026-12-01_synthetic"). Writes <out_root>/<prefix>_top_down/ and
    <out_root>/<prefix>_bottom_up/ with predictions/ (never overwrites a folder that exists).
    Output: dict with the run folders, the bottom-up NextVisitPrediction, the two demand tables, the input
    tables (completion rates, delay curves) and the counts that must be reported (weeks without a reference,
    customers on the fallback hazard, doses without a due date, doses whose vaccine has no disease).
    """
    from pathlib import Path

    origin, train_start, data_end = (pd.Timestamp(x).normalize() for x in (origin, train_start, data_end))
    T = tables
    weeks = forecast_weeks(origin, data_end)
    top_down, skipped = top_down_weeks(T["weekly_doses"], T["calendar_week"], T.get("vaccine_disease_full", T["vaccine_disease"]), weeks, origin)
    timing, timing_counts = pb.dose_timing(T["candidates"], T["spells"], T["customer"], origin, train_start)
    rates, curves = pb.completion_rates(timing), pb.delay_curves(timing)
    fallback = pb.pooled_spell_hazard(T["spells"], origin)
    pred, counts = bottom_up_predict(T["candidates"], T["spells"], T["customer"], rates, curves, fallback, origin)
    thresholds, threshold_table = baseline_thresholds(T["candidates"], T["spells"], T["customer"], origin, train_start)
    start_rates = pb.regimen_start_rates(T["spells"], T["dose_history"], T["customer"], origin, train_start)
    new_counts, first_diseases = pb.new_customer_counts(T["visits"], T["customer"], origin, train_start)
    regimen_diseases = regimen_disease_pairs(T["regimen"])
    demand = bottom_up_demand(T["candidates"], T["spells"], T["customer"], curves, start_rates, new_counts, first_diseases,
                              regimen_diseases, weeks, origin, (origin - train_start).days / 365.25)
    scale = float(T.get("sample_scale", 1.0))
    for col in ("component_1", "component_2", "component_3", "existing_doses", "new_customer_doses", "doses"):
        demand[col] = demand[col] * scale  # the customers are a sample of the full sample: scale the sums up
    _, unmapped_info = pb.doses_by_disease(T["weekly_doses"], T.get("vaccine_disease_full", T["vaccine_disease"]))
    root = Path(out_root)
    dirs = {}
    for name, key in (("top_down", None), ("bottom_up", pred)):
        run = root / f"{run_name_prefix}_{name}"
        if run.exists():
            raise FileExistsError(f"{run} exists; results are never overwritten")
        dirs[name] = run
    write_baseline_run(dirs["top_down"], "top_down", None, top_down.rename(columns={"forecast": "doses"}), origin)
    days_waited = spells_d0 = T["spells"][T["spells"].split.eq("test")].drop_duplicates("customer_id").set_index("customer_id").days_waited_at_origin
    write_baseline_run(dirs["bottom_up"], "bottom_up", pred, demand, origin, days_waited.loc[pred.customer_ids].to_numpy().astype(int))
    import json
    (dirs["bottom_up"] / "thresholds.json").write_text(json.dumps(thresholds, indent=1))
    threshold_table.to_csv(dirs["bottom_up"] / "threshold_table.csv", index=False)
    counts.update({"sample_scale": scale, "n_weeks_without_top_down_reference": len(skipped), "n_doses_empty_vaccine_id": unmapped_info["n_empty_vaccine_id"], "n_doses_unknown_vaccine_id": unmapped_info["n_unknown_vaccine_id"], "share_weekly_doses_left_out": unmapped_info["share_left_out"], **timing_counts})
    return {"run_dirs": dirs, "thresholds": thresholds, "prediction": pred, "top_down": top_down, "bottom_up_demand": demand, "rates": rates,
            "curves": curves, "fallback_hazard": fallback, "skipped_weeks": pd.DataFrame(skipped), "counts": counts}


def forecast_weeks(origin: pd.Timestamp, data_end: pd.Timestamp) -> pd.DatetimeIndex:
    """The Mondays of the forecast weeks: from the first Monday after the origin to the last observed day.

    Example: origin 2025-10-31 (a Friday) gives 2025-11-03, 2025-11-10, ...
    """
    origin, data_end = pd.Timestamp(origin).normalize(), pd.Timestamp(data_end).normalize()
    return pd.date_range(origin + pd.Timedelta(days=(7 - origin.day_of_week) % 7 or 7), data_end, freq="7D")


def top_down_weeks(weekly_doses: pd.DataFrame, calendar_week: pd.DataFrame, vaccine_disease: pd.DataFrame, weeks,
                   origin: pd.Timestamp) -> tuple[pd.DataFrame, list]:
    """The top-down forecast of every week of ``weeks``, and the weeks skipped for lack of a reference week (with the reason)."""
    week_totals = pb.weekly_totals_by_tet_offset(weekly_doses, calendar_week, vaccine_disease, origin)
    parts, skipped = [], []
    for wk in weeks:
        try:
            parts.append(top_down_forecast(week_totals, calendar_week, [wk], origin))
        except ValueError as err:
            skipped.append({"week_start": wk, "reason": str(err)})
    top_down = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["disease", "week_start", "forecast", "reference_week_start"])
    return top_down, skipped


def regimen_disease_pairs(regimen: pd.DataFrame) -> pd.DataFrame:
    """The diseases of each regimen, from its first dose: columns regimen_id, disease. Example: a regimen for "flu, hep B" gives two rows."""
    from schedpred import due_dates

    reg1 = regimen[regimen.dose_no == 1][["regimen_id", "disease_list"]].drop_duplicates("regimen_id")
    return reg1.assign(disease=reg1.disease_list.map(due_dates.split_diseases)).explode("disease").dropna(subset=["disease"])[["regimen_id", "disease"]]


# ---------------------------------------------------------------------------------------------
# The bottom-up baseline run on groups of customers, one group at a time
# ---------------------------------------------------------------------------------------------
# The full population does not fit in memory at once. Every estimate of the bottom-up baseline is either a table whose rows each
# depend on one customer (the dose timing, the held-out rows) or a sum of counts over customers (start rates, new customers,
# component 1, the population at risk), so it is built on each group of customers and the groups are put together:
#   1. part_estimates on each group;  2. combine_estimates once;  3. part_predictions on each group;  4. combine_demand once.
# The result equals the run on every customer at once, up to the order of float additions.

def part_estimates(tables: dict, origin: pd.Timestamp, train_start: pd.Timestamp) -> dict:
    """Step 1 on the tables of one group of customers: the dose timing rows, the counts of the start rates and of the new
    customers, the held-out rows and the weight totals. Output: dict of DataFrames and a dict "totals" of numbers.
    """
    T = tables
    origin, train_start = pd.Timestamp(origin).normalize(), pd.Timestamp(train_start).normalize()
    timing, timing_counts = pb.dose_timing(T["candidates"], T["spells"], T["customer"], origin, train_start)
    n_start, n_risk = pb.regimen_start_counts(T["spells"], T["dose_history"], T["customer"], origin, train_start)
    new_counts, first_doses, first_visits = pb.new_customer_tallies(T["visits"], T["customer"], origin, train_start)
    held, ended = held_out_candidates(T["candidates"], T["spells"], T["customer"], origin)
    weight = T["customer"].sample_weight
    return {"timing": timing, "start_counts": n_start, "risk_counts": n_risk, "new_counts": new_counts,
            "first_doses": first_doses, "first_visits": first_visits, "held_out_candidates": held, "held_out_spells": ended,
            "totals": {"n_without_due_date": timing_counts["n_without_due_date"], "weight_sum": float(weight.sum()),
                       "weight_count": int(weight.count())}}


def combine_estimates(parts: list[dict], spells: pd.DataFrame, origin: pd.Timestamp) -> dict:
    """Step 2: the estimates over every group of step 1, with ``spells`` the spell table of every customer.

    Output: dict with rates, curves, fallback_hazard, thresholds, threshold_table, start_rates, new_counts, first_diseases and
    totals (n_doses, n_without_due_date, weight_sum, weight_count).
    """
    origin = pd.Timestamp(origin).normalize()
    stack = {key: pd.concat([p[key] for p in parts], ignore_index=True) for key in parts[0] if key != "totals"}
    timing = stack["timing"]
    fit = timing[~timing.customer_id.isin(_held_out_ids(spells, origin))]  # the timing rows without the held-out customers
    thresholds, table = thresholds_from_held_out(stack["held_out_candidates"], stack["held_out_spells"], pb.completion_rates(fit))
    new_counts, first_diseases = pb.new_customers_from_tallies(stack["new_counts"], stack["first_doses"], stack["first_visits"])
    totals = {key: sum(p["totals"][key] for p in parts) for key in parts[0]["totals"]}
    totals["n_doses"] = int(len(timing))
    return {"rates": pb.completion_rates(timing), "curves": pb.delay_curves(timing), "fallback_hazard": pb.pooled_spell_hazard(spells, origin),
            "thresholds": thresholds, "threshold_table": table,
            "start_rates": pb.regimen_start_rates_from_counts(stack["start_counts"], stack["risk_counts"]),
            "new_counts": new_counts, "first_diseases": first_diseases, "totals": totals}


def part_predictions(tables: dict, estimates: dict, origin: pd.Timestamp, data_end: pd.Timestamp) -> dict:
    """Step 3 on the tables of one group of customers: the step 1 prediction of its test customers, component 1 of the demand,
    the population at risk of component 2 and the days waited at the origin. Output: dict.
    """
    T = tables
    origin = pd.Timestamp(origin).normalize()
    pred, counts = bottom_up_predict(T["candidates"], T["spells"], T["customer"], estimates["rates"], estimates["curves"],
                                     estimates["fallback_hazard"], origin)
    days_waited = T["spells"][T["spells"].split.eq("test")].drop_duplicates("customer_id").set_index("customer_id").days_waited_at_origin
    return {"prediction": pred, "counts": counts,
            "component_1": demand_component_1(T["candidates"], T["spells"], T["customer"], estimates["curves"],
                                              forecast_weeks(origin, data_end), origin),
            "at_risk": customers_at_risk_at_origin(T["spells"], T["customer"], origin),
            "days_waited": days_waited.loc[pred.customer_ids].to_numpy().astype(int)}


def combine_demand(component_1: list, at_risk: list, estimates: dict, regimen: pd.DataFrame, weeks, sample_scale: float) -> pd.DataFrame:
    """Step 4: the weekly demand of the bottom-up baseline from the component 1 tables and the populations at risk of every group.

    Output: the demand table of ``run_baselines`` (scaled by ``sample_scale``, as there).
    """
    comp1 = pd.concat(component_1, ignore_index=True).groupby(["disease", "week_start"], as_index=False).component_1.sum()
    risk = pd.concat(at_risk)
    risk = risk.groupby(level=0, dropna=False).sum().rename_axis("age_bin")
    totals = estimates["totals"]
    demand = assemble_demand(comp1, risk, estimates["start_rates"], estimates["new_counts"], estimates["first_diseases"],
                             totals["weight_sum"], totals["weight_count"], regimen_disease_pairs(regimen), weeks)
    for col in ("component_1", "component_2", "component_3", "existing_doses", "new_customer_doses", "doses"):
        demand[col] = demand[col] * sample_scale
    return demand
