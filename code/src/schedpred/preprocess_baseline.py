"""Inputs of the two simple baselines (data contract clause 4.3; module: preprocess).

Everything here is built from part 2 and part 3 tables only, never from data/raw/, and every function
takes the forecast origin as a required argument (clause 1.2): rows dated after the origin are dropped
before anything is computed, so nothing after the origin leaks into a baseline. Tables built:

- ``doses_by_disease``: weekly doses split to diseases with the vaccine_disease table;
- ``weekly_totals_by_tet_offset``: those totals with the number of weeks from the Lunar New Year (Tet);
- ``dose_timing``: how late each candidate dose was given after its due date, as a Kaplan-Meier curve
  censored at the origin, from which ``completion_rates`` and the delay curves of the bottom-up baseline come;
- ``regimen_start_rates``: monthly share of customers who start a regimen;
- ``new_customer_counts``: first-time and returning customers by month and age group;
- ``pooled_spell_hazard``: the plain hazard of the next visit by days since the last visit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from schedpred import due_dates, groups

DAY = pd.Timedelta(days=1)
COMPLETION_DAYS = 365  # a dose counts as completed when given within this many days after its due date
EARLY_LIMIT_DAYS = 60  # doses given earlier than this before the due date are counted at -60
DELAY_GRID = np.arange(-EARLY_LIMIT_DAYS, COMPLETION_DAYS + 1)  # offsets from the due date, in days
MIN_GROUP_DOSES = 50  # smaller groups fall back to the pooled curve of the regimen dose, then of all doses
RETURNING_GAP_DAYS = 730  # a customer back after this many days without a provider visit is "returning"


def _origin(origin) -> pd.Timestamp:
    if origin is None:
        raise ValueError("origin is required")
    return pd.Timestamp(origin).normalize()


def doses_by_disease(weekly_doses: pd.DataFrame, vaccine_disease: pd.DataFrame,
                     empty_vaccine_mode: str = "disease_list") -> tuple[pd.DataFrame, dict]:
    """Weekly doses per disease. A dose of a combination vaccine counts once for each of its diseases.

    Input: weekly_doses (part 2), vaccine_disease (part 3, clause 3.1, from the full data), and what to do with
    doses whose vaccine_id is empty: "disease_list" (the default: they take the diseases of the column disease_list of the
    same weekly_doses row) or "leave_out" (they are left out and their share is reported). Doses of a vaccine_id that is not in
    vaccine_disease are always left out and counted.
    Output: (table disease, week_start, doses; dict with n_doses_total, n_empty_vaccine_id, n_unknown_vaccine_id,
    share_left_out). Example: 10 doses of a vaccine that covers measles and rubella give 10 for each.
    """
    if empty_vaccine_mode not in ("leave_out", "disease_list"):
        raise ValueError("empty_vaccine_mode must be leave_out or disease_list")
    w = weekly_doses.copy()
    w["week_start"] = pd.to_datetime(w.week_start)
    empty = w.vaccine_id.isna()
    known = set(vaccine_disease.vaccine_id.dropna().astype(int))
    unknown = ~empty & ~w.vaccine_id.isin(known)
    mapped = w[~empty & ~unknown][["week_start", "vaccine_id", "doses"]].merge(
        vaccine_disease[["vaccine_id", "disease"]].drop_duplicates(), on="vaccine_id")[["week_start", "disease", "doses"]]
    parts = [mapped]
    if empty_vaccine_mode == "disease_list" and empty.any():
        e = w[empty][["week_start", "disease_list", "doses"]]
        e = e.assign(disease=e.disease_list.map(due_dates.split_diseases)).explode("disease").dropna(subset=["disease"])
        parts.append(e[["week_start", "disease", "doses"]])
    out = pd.concat(parts).groupby(["disease", "week_start"], as_index=False).doses.sum()
    left = float(w.doses[unknown].sum() + (w.doses[empty].sum() if empty_vaccine_mode == "leave_out" else 0.0))
    info = {"n_doses_total": float(w.doses.sum()), "n_empty_vaccine_id": float(w.doses[empty].sum()),
            "n_unknown_vaccine_id": float(w.doses[unknown].sum()), "share_left_out": left / float(w.doses.sum())}
    return out, info


def weekly_totals_by_tet_offset(weekly_doses: pd.DataFrame, calendar_week: pd.DataFrame, vaccine_disease: pd.DataFrame,
                                origin: pd.Timestamp, empty_vaccine_mode: str = "disease_list") -> pd.DataFrame:
    """Weekly doses per disease up to the origin, with the weeks from Tet.

    Only weeks that end on or before the origin are kept. Output columns: disease, week_start,
    weeks_to_tet (negative before Tet), tet_date, cycle_year (year of the Tet of the week), doses.
    Example: the week starting 2025-02-03 has weeks_to_tet = +1 (Tet was 2025-01-29, in the week of 2025-01-27).
    """
    origin = _origin(origin)
    totals, _ = doses_by_disease(weekly_doses, vaccine_disease, empty_vaccine_mode)
    totals = totals[totals.week_start + pd.Timedelta(days=6) <= origin]
    cal = calendar_week[["week_start", "weeks_to_tet", "tet_date"]].assign(week_start=lambda d: pd.to_datetime(d.week_start))
    out = totals.merge(cal, on="week_start", how="left")
    out["cycle_year"] = pd.to_datetime(out.tet_date).dt.year
    return out[["disease", "week_start", "weeks_to_tet", "tet_date", "cycle_year", "doses"]].reset_index(drop=True)


def _km_not_given(time: np.ndarray, given: np.ndarray, weight: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Weighted Kaplan-Meier S(g) = chance the dose is still not given g days after its due date, g in ``grid``.

    ``time`` is the day of the dose or of the censoring (origin minus due date); ``given`` is 1 for a dose.
    """
    order = np.argsort(time, kind="stable")
    t, e, w = time[order], given[order].astype(bool), weight[order]
    surv = np.ones(len(grid))
    events = np.unique(t[e])
    s, j = 1.0, 0
    at_risk_total = w.sum()
    cum_before = np.concatenate([[0.0], np.cumsum(w)])
    for u in events:
        lo, hi = np.searchsorted(t, u, "left"), np.searchsorted(t, u, "right")
        risk = at_risk_total - cum_before[lo]
        d = w[lo:hi][e[lo:hi]].sum()
        while j < len(grid) and grid[j] < u:
            surv[j] = s
            j += 1
        s *= 1.0 - d / risk
    surv[j:] = s
    return np.clip(surv, 0.0, 1.0)


def dose_timing(candidates: pd.DataFrame, spells: pd.DataFrame, customer: pd.DataFrame, origin: pd.Timestamp,
                train_start: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """One row per candidate dose of the training spells: when it was given after its due date, or censored.

    A candidate (customer, candidate_id) is followed from its first training spell. The dose is given when a
    training spell that ended with a visit has is_given_at_next_visit = 1 for it; the time is the end date of that spell minus
    the due date, never below -60. A dose not given by the origin is censored at (origin - due date): it may
    still be given later (a dose due 2025-09-15 and not given by 2025-10-31 may be given in December).
    Doses with no due date, or due before the training start, are left out (the first are counted). Customer type and age group are taken at the due date.
    Output: (table customer_id, candidate_id, regimen_id, dose_no, age_bin, customer_type, sample_weight, time, given;
    dict of counts).
    """
    origin, train_start = _origin(origin), pd.Timestamp(train_start).normalize()
    tr = spells[spells.split.eq("train")][["spell_id", "customer_id", "start_date", "end_date", "event", "sample_weight"]]
    tr = tr[pd.to_datetime(tr.end_date) <= origin]
    c = candidates.merge(tr, on="spell_id")
    c = c[c.is_given_at_next_visit.notna()]
    n_no_due = int(c[c.due_date.isna()].drop_duplicates(["customer_id", "candidate_id"]).shape[0])
    c = c[c.due_date.notna()].copy()
    c["due_date"] = pd.to_datetime(c.due_date)
    c = c[c.due_date >= train_start]  # a dose due before the training start was followed only from the start: left out (no entry time in the curve)
    c["end_date"] = pd.to_datetime(c.end_date)
    first = c.sort_values("start_date").drop_duplicates(["customer_id", "candidate_id"])
    gave = c[(c.is_given_at_next_visit == 1) & (c.event == 1)].groupby(["customer_id", "candidate_id"]).end_date.min().rename("given_on")
    d = first.drop_duplicates(["customer_id", "candidate_id"]).merge(gave, on=["customer_id", "candidate_id"], how="left")
    d = d[d.due_date <= origin]
    d["given"] = d.given_on.notna().astype(int)
    d["time"] = np.where(d.given == 1, (d.given_on - d.due_date).dt.days, (origin - d.due_date).dt.days)
    d["time"] = np.maximum(d.time, -EARLY_LIMIT_DAYS).astype(int)
    cust = customer.drop_duplicates("customer_id").set_index("customer_id")
    birth = pd.to_datetime(d.customer_id.map(cust.birth_date))
    d["age_bin"] = groups.age_bin(birth.reset_index(drop=True), d.due_date.reset_index(drop=True)).to_numpy()
    d["customer_type"] = groups.customer_type_at(
        d.customer_id.map(cust.first_package_date).reset_index(drop=True),
        d.customer_id.map(cust.first_single_date).reset_index(drop=True), d.due_date.reset_index(drop=True)).to_numpy()
    d = d[["customer_id", "candidate_id", "regimen_id", "dose_no", "age_bin", "customer_type", "sample_weight", "time", "given"]]
    return d.reset_index(drop=True), {"n_doses": int(len(d)), "n_without_due_date": n_no_due}


def completion_rates(timing: pd.DataFrame) -> pd.DataFrame:
    """Share of candidate doses given within 365 days after the due date, by regimen, dose, age group and customer type.

    Kaplan-Meier on the time from the due date, censored at the origin, so a dose due within 365 days
    before the origin is not counted as "not completed". Groups with fewer than 50 doses take the rate of
    their regimen dose, then of all doses (column level says which). Output columns: regimen_id, dose_no,
    age_bin, customer_type, n, rate, level. Note: this is the chance the dose is given at all within
    365 days, not the chance that it is given at the next visit.
    Example: 10 doses due, 8 given within 365 days, none censored: rate 0.8.
    """
    pooled_all = _rate(timing)
    rows = []
    reg_rate = {k: (_rate(g), len(g)) for k, g in timing.groupby(["regimen_id", "dose_no"])}
    for key, g in timing.groupby(["regimen_id", "dose_no", "age_bin", "customer_type"], dropna=False):
        if len(g) >= MIN_GROUP_DOSES:
            rows.append((*key, len(g), _rate(g), "group"))
        else:
            r, n = reg_rate[(key[0], key[1])]
            rows.append((*key, len(g), r, "regimen_dose") if n >= MIN_GROUP_DOSES else (*key, len(g), pooled_all, "overall"))
    return pd.DataFrame(rows, columns=["regimen_id", "dose_no", "age_bin", "customer_type", "n", "rate", "level"])


def _rate(g: pd.DataFrame) -> float:
    if g.empty:
        return float("nan")
    s = _km_not_given(g.time.to_numpy(float), g.given.to_numpy(int), g.sample_weight.to_numpy(float), np.array([COMPLETION_DAYS]))
    return float(min(max(1.0 - s[0], 0.0), 1.0))


def delay_curves(timing: pd.DataFrame) -> pd.DataFrame:
    """Chance a dose is still not given g days after its due date, g from -60 to 365, by regimen dose.

    Same Kaplan-Meier as ``completion_rates``. Regimen doses with fewer than 50 doses use the curve of all
    doses (regimen_id and dose_no empty for that row, also kept as the fallback). Output columns:
    regimen_id, dose_no, offset_day, not_given, n.
    """
    parts = []
    for key, g in [(None, timing), *timing.groupby(["regimen_id", "dose_no"])]:
        if key is not None and len(g) < MIN_GROUP_DOSES:
            continue
        s = _km_not_given(g.time.to_numpy(float), g.given.to_numpy(int), g.sample_weight.to_numpy(float), DELAY_GRID)
        parts.append(pd.DataFrame({"regimen_id": key[0] if key else pd.NA, "dose_no": key[1] if key else pd.NA,
                                   "offset_day": DELAY_GRID, "not_given": s, "n": len(g)}))
    return pd.concat(parts, ignore_index=True)


def pooled_spell_hazard(spells: pd.DataFrame, origin: pd.Timestamp) -> np.ndarray:
    """Hazard of the next visit on day j since the last visit (j = 1..731) from the training spells, pooled over customers.

    A spell is at risk on day j when days_before_training_start < j <= duration_days; it has the event on its last day when
    event is 1. Used as the fallback for a customer with no candidate that has a due date. Output: array of 731.
    Example: 100 spells at risk on day 30 and 4 of them end on day 30: hazard 0.04.
    """
    origin = _origin(origin)
    tr = spells[spells.split.eq("train") & (pd.to_datetime(spells.end_date) <= origin)]
    dur = tr.duration_days.to_numpy(int).clip(1, 731)
    entry = tr.days_before_training_start.to_numpy(int)
    w = tr.sample_weight.to_numpy(float)
    ev = (tr.event.to_numpy(int) == 1) & (tr.duration_days.to_numpy(int) <= 730)
    events = np.bincount(dur[ev], weights=w[ev], minlength=732)[1:732]
    start = np.bincount(np.minimum(entry, 731), weights=w, minlength=733)  # at risk from day entry + 1
    ends = np.bincount(dur, weights=w, minlength=733)  # last day at risk
    at_risk = np.cumsum(start)[:731] - np.concatenate([[0.0], np.cumsum(ends)[:730]])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(at_risk > 0, events / at_risk, 0.0).clip(0.0, 1.0)


def regimen_start_rates(spells: pd.DataFrame, dose_history: pd.DataFrame, customer: pd.DataFrame, origin: pd.Timestamp,
                        train_start: pd.Timestamp) -> pd.DataFrame:
    """For each calendar month (1 to 12), regimen and age group: starts per customer-month at risk in the training window.

    A start is a provider dose number 1 of a regimen. A customer is at risk in a month when a training
    spell is open on the first day of the month. Output columns: month, regimen_id, age_bin, n_starts,
    n_at_risk, rate. Example: 12 starts among 4,000 customers at risk in a March gives 0.003.
    """
    return regimen_start_rates_from_counts(*regimen_start_counts(spells, dose_history, customer, origin, train_start))


def regimen_start_counts(spells: pd.DataFrame, dose_history: pd.DataFrame, customer: pd.DataFrame, origin: pd.Timestamp,
                         train_start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two counts behind ``regimen_start_rates``: (starts: month, regimen_id, age_bin, n_starts; at risk: month, age_bin, n_at_risk).

    Each count is a sum over customers, so the counts of separate groups of customers add up to the counts of all of them.
    Example: 7 starts in one group of customers and 5 in another give 12 starts.
    """
    origin, train_start = _origin(origin), pd.Timestamp(train_start).normalize()
    tr = spells[spells.split.eq("train")]
    tr = tr.assign(start_date=pd.to_datetime(tr.start_date), end_date=pd.to_datetime(tr.end_date))
    cust = customer.drop_duplicates("customer_id").set_index("customer_id")
    first_dose = dose_history[dose_history.source.eq("internal") & dose_history.completed_on.notna() & dose_history.dose_no.eq(1)]
    first_dose = first_dose.assign(day=pd.to_datetime(first_dose.completed_on).dt.normalize())
    first_dose = first_dose[(first_dose.day >= train_start) & (first_dose.day <= origin)]
    starts, risk = [], []
    for m0 in pd.date_range(train_start.replace(day=1), origin, freq="MS"):
        m1 = m0 + pd.offsets.MonthBegin(1)
        open_ = tr[(tr.start_date <= m0) & (tr.end_date > m0)].drop_duplicates("customer_id")
        age = groups.age_bin(pd.to_datetime(open_.customer_id.map(cust.birth_date)).reset_index(drop=True), m0).to_numpy()
        risk.append(pd.DataFrame({"month": m0.month, "age_bin": age}))
        s = first_dose[(first_dose.day >= max(m0, train_start)) & (first_dose.day < m1)]
        a = groups.age_bin(pd.to_datetime(s.customer_id.map(cust.birth_date)).reset_index(drop=True), m0).to_numpy()
        starts.append(pd.DataFrame({"month": m0.month, "regimen_id": s.regimen_id.to_numpy(), "age_bin": a}))
    n_risk = pd.concat(risk).groupby(["month", "age_bin"], dropna=False).size().rename("n_at_risk").reset_index()
    n_start = pd.concat(starts).groupby(["month", "regimen_id", "age_bin"], dropna=False).size().rename("n_starts").reset_index()
    return n_start, n_risk


def regimen_start_rates_from_counts(n_start: pd.DataFrame, n_risk: pd.DataFrame) -> pd.DataFrame:
    """Add up the counts of ``regimen_start_counts`` (from one or several groups of customers, stacked) and divide.

    Output: the table of ``regimen_start_rates``. Example: 12 starts and 4,000 customer-months at risk give 0.003.
    """
    n_risk = n_risk.groupby(["month", "age_bin"], dropna=False).n_at_risk.sum().reset_index()
    n_start = n_start.groupby(["month", "regimen_id", "age_bin"], dropna=False).n_starts.sum().reset_index()
    out = n_start.merge(n_risk, on=["month", "age_bin"], how="left")
    out["rate"] = out.n_starts / out.n_at_risk
    return out


def new_customer_counts(visits: pd.DataFrame, customer: pd.DataFrame, origin: pd.Timestamp,
                        train_start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """First-time and returning customers by calendar month and age group, and the typical diseases of a first visit.

    The first visit is recomputed from the provider visits up to the origin (never from a customer field that
    may use later data). A returning customer is back at the provider after 730 days or more without a provider
    visit. Counts cover the training window. Output: (counts: year, month, age_bin, kind, n; first-visit diseases:
    age_bin, disease, share of first visits that include the disease).
    Example: 1,200 first visits of babies of 1-2 months in a March, of which 90% include hepatitis B.
    """
    return new_customers_from_tallies(*new_customer_tallies(visits, customer, origin, train_start))


def new_customer_tallies(visits: pd.DataFrame, customer: pd.DataFrame, origin: pd.Timestamp,
                         train_start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The counts behind ``new_customer_counts``: (customers: year, month, age_bin, kind, n; first-visit doses: age_bin, disease, n;
    first visits: age_bin, n_first).

    A first or returning visit depends only on the visits of its own customer, so the counts of separate groups of customers
    add up to the counts of all of them. Example: 700 first visits in one group and 500 in another give 1,200.
    """
    origin, train_start = _origin(origin), pd.Timestamp(train_start).normalize()
    pv = visits[visits.source.eq("provider")].assign(visit_date=lambda d: pd.to_datetime(d.visit_date))
    pv = pv[pv.visit_date <= origin].sort_values(["customer_id", "visit_date"])
    gap = pv.groupby("customer_id").visit_date.diff().dt.days
    pv = pv.assign(kind=np.where(gap.isna(), "first_time", np.where(gap >= RETURNING_GAP_DAYS, "returning", "other")))
    pv = pv[pv.kind.ne("other") & (pv.visit_date >= train_start)]
    cust = customer.drop_duplicates("customer_id").set_index("customer_id")
    pv = pv.assign(age_bin=groups.age_bin(pd.to_datetime(pv.customer_id.map(cust.birth_date)).reset_index(drop=True),
                                          pv.visit_date.reset_index(drop=True)).to_numpy(), month=pv.visit_date.dt.month,
                   year=pv.visit_date.dt.year)
    counts = pv.groupby(["year", "month", "age_bin", "kind"], dropna=False).size().rename("n").reset_index()
    first = pv[pv.kind.eq("first_time")][["age_bin", "diseases"]].explode("diseases").dropna(subset=["diseases"])
    n_first = pv[pv.kind.eq("first_time")].groupby("age_bin", dropna=False).size().rename("n_first").reset_index()
    dis = first.groupby(["age_bin", "diseases"]).size().rename("n").reset_index().rename(columns={"diseases": "disease"})
    return counts, dis, n_first


def new_customers_from_tallies(counts: pd.DataFrame, dis: pd.DataFrame, n_first: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add up the counts of ``new_customer_tallies`` (from one or several groups of customers, stacked) into the output of
    ``new_customer_counts``. Example: 1,080 of 1,200 first visits include hepatitis B: share 0.9.
    """
    counts = counts.groupby(["year", "month", "age_bin", "kind"], dropna=False).n.sum().reset_index()
    n_first = n_first.groupby("age_bin", dropna=False).n_first.sum()
    dis = dis.groupby(["age_bin", "disease"]).n.sum().reset_index()
    dis["share"] = dis.n / dis.age_bin.map(n_first)
    return counts, dis[["age_bin", "disease", "share"]]
