"""Candidate doses and due dates at a forecast origin, and the historical delay distribution.

Everything here is a pure function of the data and an explicit ``origin``: only facts dated on
or before the end of the origin day are used (project rules 8a, 8b, 8c).

Facts that may be used (8b):
- a dose given at the provider: ``completed_on`` <= origin;
- a dose given elsewhere: known only once entered, ``schedule_created_at`` <= origin (8c);
- a schedule row exists: ``schedule_created_at`` <= origin (yes/no only, never its date or status);
- regimen rules from B_4 and the customer's birth date / first purchase dates.
``expected_date``, ``status``, ``schedule_updated_at`` and ``package_planned_date`` are never read:
the input is cut down to ``DOSE_COLUMNS`` before anything else.

Due date of dose k+1 = ``completed_on`` of dose k + ``interval_days`` of dose k (B_4, project rules
4.2). It is a reference point only; how early or late customers really come is learned by
:func:`delay_distribution`.

Candidates are built per disease; every disease with a launched regimen is a candidate and the old rules are
features, computed from the doses known on the prediction date; see the section "Candidates at disease level".
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from schedpred import config, groups

DOSE_COLUMNS = ("dose_id", "customer_id", "patient_regimen_id", "regimen_id", "dose_no", "vaccine_id",
                "source", "completed_on", "schedule_created_at")
REGIMEN_COLUMNS = ("regimen_id", "dose_no", "n_doses", "product_id", "disease_list", "interval_days",
                   "min_age_days", "max_age_days")
CUSTOMER_COLUMNS = ("customer_id", "birth_date", "first_package_date", "first_single_date", "sample_weight")

NEVER_CUTOFF_DAYS = 365  # a dose not given within this many days after its due date counts as never given
EARLY_LIMIT_DAYS = 60  # doses given earlier than this before the due date are counted at -60
MIN_PAIRS = 50  # smallest group for its own delay distribution; smaller groups fall back


def _end_of(origin: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(origin).normalize() + pd.Timedelta(days=1)


def _doses(dose_history: pd.DataFrame) -> pd.DataFrame:
    return dose_history[list(DOSE_COLUMNS)].copy()


def known_given(dose_history: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Doses known to be given at the end of ``origin``: at the provider by completed_on, elsewhere
    only once entered (schedule_created_at <= origin)."""
    d = _doses(dose_history)
    end = _end_of(origin)
    given = d.completed_on.notna() & (d.completed_on < end)
    external = d.source.eq("external")
    known = given & (~external | (d.schedule_created_at < end))
    return d[known.fillna(False)]


def provider_activity_dates(dose_history: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Activity at the provider known at the origin (8a/8k): doses given there and schedule rows created there."""
    d = _doses(dose_history)
    end = _end_of(origin)
    internal = d[d.source.eq("internal")]
    given = internal.loc[internal.completed_on < end, ["customer_id", "completed_on"]].rename(
        columns={"completed_on": "date"})
    created = internal.loc[internal.schedule_created_at < end, ["customer_id", "schedule_created_at"]]
    created = created.assign(date=created.schedule_created_at.dt.normalize())[["customer_id", "date"]]
    return pd.concat([given, created], ignore_index=True)


def tracked_customers(dose_history: pd.DataFrame, origin: pd.Timestamp) -> pd.Index:
    """Customers active at the provider in the 2 years up to the origin (8m, group 1)."""
    act = provider_activity_dates(dose_history, origin)
    start = pd.Timestamp(origin).normalize() - pd.DateOffset(years=2) + pd.Timedelta(days=1)
    return pd.Index(act.loc[act.date >= start, "customer_id"].unique(), name="customer_id")


def entry_dates(dose_history: pd.DataFrame, origin: pd.Timestamp) -> pd.Series:
    """Observation entry (8a): first provider activity on/after the sample start, known at the origin."""
    act = provider_activity_dates(dose_history, origin)
    act = act[act.date >= config.SAMPLE_START]
    return act.groupby("customer_id").date.min()




# --- Delay distribution ------------------------------------------------------------------


def delay_pairs(dose_history: pd.DataFrame, regimen: pd.DataFrame, customer: pd.DataFrame,
                origin: pd.Timestamp) -> pd.DataFrame:
    """One row per (dose k known given, next dose k+1 due on or before the origin), with the outcome
    seen by the origin: given (at the provider or elsewhere, with its delay) or censored at the origin.

    ``start`` = first day the pair is observed (days from the due date): the customer's observation
    entry (8a) or ``-EARLY_LIMIT_DAYS``, whichever is later. ``time`` = delay of the event, or the
    censoring day (origin - due date).
    """
    origin = pd.Timestamp(origin).normalize()
    reg = regimen[list(REGIMEN_COLUMNS)]
    known = known_given(dose_history, origin).sort_values(["patient_regimen_id", "dose_no", "completed_on"])
    known = known.drop_duplicates(["patient_regimen_id", "dose_no"])
    prev = known.merge(reg[["regimen_id", "dose_no", "n_doses", "interval_days"]], on=["regimen_id", "dose_no"])
    prev = prev[(prev.dose_no < prev.n_doses) & prev.interval_days.notna()]
    prev = prev.assign(due_date=prev.completed_on + pd.to_timedelta(prev.interval_days.astype(int), unit="D"),
                       next_dose_no=prev.dose_no + 1)
    prev = prev[(prev.due_date >= config.TRAIN_START) & (prev.due_date <= origin)]
    nxt = known[["patient_regimen_id", "dose_no", "completed_on", "source"]].rename(
        columns={"dose_no": "next_dose_no", "completed_on": "next_completed_on", "source": "next_source"})
    p = prev.merge(nxt, on=["patient_regimen_id", "next_dose_no"], how="left")
    p["event"] = p.next_completed_on.notna()
    p["time"] = np.where(p.event, (p.next_completed_on - p.due_date).dt.days, (origin - p.due_date).dt.days)
    p["time"] = p.time.clip(lower=-EARLY_LIMIT_DAYS)
    entry = p.customer_id.map(entry_dates(dose_history, origin))
    p["start"] = np.maximum((entry - p.due_date).dt.days.fillna(np.inf), -EARLY_LIMIT_DAYS)
    p = p[p.start <= p.time]  # not observed before the event / censoring (incl. no entry by the origin)
    p = p.merge(reg[["regimen_id", "dose_no", "disease_list"]].rename(columns={"dose_no": "next_dose_no"}),
                on=["regimen_id", "next_dose_no"], how="left")
    p["sample_weight"] = p.customer_id.map(customer.set_index("customer_id").sample_weight)
    return p[["customer_id", "patient_regimen_id", "regimen_id", "next_dose_no", "disease_list", "due_date",
              "start", "time", "event", "next_source", "sample_weight"]].rename(columns={"next_dose_no": "dose_no"})


def _km(start: np.ndarray, time: np.ndarray, event: np.ndarray, w: np.ndarray, cutoff: int) -> np.ndarray:
    """Weighted discrete Kaplan-Meier with left truncation on days -EARLY_LIMIT..cutoff.

    Returns P(given on day t) for t in -EARLY_LIMIT..cutoff; 1 - sum = share never given by cutoff.
    """
    days = np.arange(-EARLY_LIMIT_DAYS, cutoff + 1)
    ev = event & (time <= cutoff)
    surv, probs = 1.0, np.zeros(len(days))
    for i, t in enumerate(days):
        at_risk = w[(start <= t) & (time >= t)].sum()
        if at_risk <= 0:
            continue
        h = w[ev & (time == t)].sum() / at_risk
        probs[i] = surv * h
        surv *= 1 - h
    return probs


def delay_distribution(
    dose_history: pd.DataFrame, regimen: pd.DataFrame, customer: pd.DataFrame,
    origin: pd.Timestamp, cutoff_days: int = NEVER_CUTOFF_DAYS,
    min_pairs: int = MIN_PAIRS, bin_days: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Delay of the next dose relative to its due date, learned from data known at the origin (a required
    argument, clause 1.2).

    Groups, finest first: (regimen_id, dose_no) -> disease_list (all doses >= 2 of regimens with
    the same diseases) -> overall. A group gets its own distribution only with ``min_pairs`` pairs.

    Returns ``(summary, bins)``:
    - summary: one row per group with n_pairs, n_given, p_never (not given within ``cutoff_days``),
      p_elsewhere (share of the given doses given elsewhere), median / p10 / p90 delay of given doses;
    - bins: probability of being given in each ``bin_days``-day delay bin, per group (sums to 1 - p_never).
    Weighted by ``sample_weight`` so the numbers describe the population (project rules 4.4).
    """
    p = delay_pairs(dose_history, regimen, customer, origin)
    levels = [("regimen_dose", ["regimen_id", "dose_no"]), ("disease", ["disease_list"]), ("overall", [])]
    rows, bins = [], []
    days = np.arange(-EARLY_LIMIT_DAYS, cutoff_days + 1)
    for level, keys in levels:
        grouped = p.groupby(keys, dropna=False) if keys else [((), p)]
        for key, g in grouped:
            if len(g) < min_pairs and level != "overall":
                continue
            key = key if isinstance(key, tuple) else (key,)
            group = f"{level}:" + "|".join(str(k) for k in key) if key else level
            probs = _km(g.start.to_numpy(float), g.time.to_numpy(float), g.event.to_numpy(bool),
                        g.sample_weight.to_numpy(float), cutoff_days)
            given = probs.sum()
            cdf = np.cumsum(probs) / given if given > 0 else np.zeros_like(probs)
            q = {f"p{int(x * 100)}_delay": int(days[min(np.searchsorted(cdf, x), len(days) - 1)])
                 if given > 0 else pd.NA for x in (0.1, 0.5, 0.9)}
            ev = g[g.event & (g.time <= cutoff_days)]
            row = {"group": group, "level": level, **dict(zip(keys, key)), "n_pairs": len(g), "n_given": len(ev),
                   "p_never": 1 - given,
                   "p_elsewhere": float(ev.sample_weight[ev.next_source.eq("external")].sum() / ev.sample_weight.sum())
                   if len(ev) else 0.0, **q}
            rows.append(row)
            edges = np.arange(-EARLY_LIMIT_DAYS, cutoff_days + 1, bin_days)
            idx = np.searchsorted(edges, days, side="right") - 1
            b = pd.DataFrame({"delay_bin_start": edges[idx], "prob": probs}).groupby("delay_bin_start").prob.sum()
            bins.append(b.reset_index().assign(group=group, level=level, **dict(zip(keys, key))))
    summary = pd.DataFrame(rows)
    bins_df = pd.concat(bins, ignore_index=True)
    order = ["group", "level", "regimen_id", "dose_no", "disease_list"]
    for df in (summary, bins_df):  # same columns whatever levels are present
        for col in order[2:]:
            if col not in df:
                df[col] = pd.NA
    summary = summary[order + [c for c in summary if c not in order]]
    bins_df = bins_df[order + ["delay_bin_start", "prob"]]
    return summary.reset_index(drop=True), bins_df




def attach_delay_group(candidates: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Add the delay group each series-in-progress candidate uses (finest available) and its p_never / median delay.

    New-disease and no-series-open candidates start a new series: their timing comes from regimen start rates
    (bottom-up component 2), not from this distribution, so they get level "none".
    """
    cols = ["p_never", "p50_delay"]
    num = lambda df: df.assign(**{c: pd.to_numeric(df[c], errors="coerce") for c in cols})  # noqa: E731
    rd = num(summary[summary.level == "regimen_dose"])[["regimen_id", "dose_no", *cols]].astype(
        {"regimen_id": "Int64", "dose_no": "Int64"})
    dis = num(summary[summary.level == "disease"])[["disease_list", *cols]].astype({"disease_list": "string"})
    overall = num(summary[summary.level == "overall"])[cols].iloc[0]

    out = candidates.copy()
    keys = out[["regimen_id", "dose_no", "disease_list"]].astype(
        {"regimen_id": "Int64", "dose_no": "Int64", "disease_list": "string"})
    a = keys.merge(rd, on=["regimen_id", "dose_no"], how="left")[cols].to_numpy(float)
    b = keys.merge(dis, on="disease_list", how="left")[cols].to_numpy(float)
    has_a, has_b = ~np.isnan(a[:, 0]), ~np.isnan(b[:, 0]) & (out.dose_no.to_numpy() > 1)
    out["delay_level"] = np.select([has_a, has_b], ["regimen_dose", "disease"], "overall")
    for i, c in enumerate(cols):
        out[c] = np.where(has_a, a[:, i], np.where(has_b, b[:, i], float(overall[c])))
    is_c = out.candidate_kind.ne("series_in_progress").to_numpy()
    out.loc[is_c, "delay_level"] = "none"
    out.loc[is_c, cols] = np.nan
    return out




# --- Candidates at disease level (clauses 3.4, 3.5) --------------------------------------------------
#
# On every prediction date every customer has one candidate for every disease that has at least one regimen launched
# by that date.
# No rule removes a disease: not a completed series, not age, not is_active, not max_age_days. The old rules are
# feature columns of each (customer, disease) candidate, computed only from the history known at the date (doses given
# at the provider; doses given elsewhere only once entered):
# - candidate_kind: series_in_progress (the next dose of an unfinished regimen course), new_disease (never received),
#   no_series_open (received, nothing in progress);
# - is_completed_regimen, n_doses_received, days_since_last_dose;
# - has_open_planned_dose and open_planned_dose_age_days (the days since the LATEST open schedule row of the disease was created; expected_date and package_planned_date are never read);
# - is_within_launched_age_range, is_older_than_every_max_age (max_age_days as they are);
# - has_waiting_time_regimen and waiting_time_end_date (the waiting time after the last dose, for example Td 10 years).
# Due dates are kept only for the next dose of a series in progress and for dose 1 at the youngest minimum age.
# The reference dose of a disease (regimen, dose number, product) is kept as attributes.
# update_candidates moves a customer state forward with the same rules.

CANDIDATE_KINDS = ("series_in_progress", "new_disease", "no_series_open")
CANDIDATE_COLUMNS = ("candidate_id", "disease", "regimen_id", "dose_no", "candidate_kind", "has_open_planned_dose",
                     "open_planned_dose_age_days", "due_date", "days_until_due_date", "is_interval_missing",
                     "reference_dose_id", "is_completed_regimen", "n_doses_received", "days_since_last_dose",
                     "is_within_launched_age_range", "is_older_than_every_max_age", "has_waiting_time_regimen",
                     "waiting_time_end_date")
# Extra columns kept in a customer state so update_candidates can continue a regimen.
STATE_CANDIDATE_EXTRA = ("patient_regimen_id", "product_id", "n_doses", "interval_days", "min_age_days",
                         "max_age_days")
VISIT_COLUMNS = ("customer_id", "visit_date", "visit_index", "source", "vaccine_ids", "diseases", "n_doses",
                 "days_since_previous_visit", "entered_in_system_date", "is_entered_before_origin")
STATE_DOSE_COLUMNS = ("patient_regimen_id", "regimen_id", "dose_no", "vaccine_id", "completed_on", "source",
                      "due_date")
# Open package rows kept in a customer state (clause 3.6): one row per disease of a dose row.
OPEN_PACKAGE_ROW_COLUMNS = ("dose_id", "disease", "schedule_created_at", "package_id")
ANCHOR_CHUNK = 20_000  # anchors per chunk in candidates_at, to bound memory on the real data
# A regimen the customer becomes old enough for within this many days after step_date is already a candidate.
C_HORIZON_DAYS = 730


def split_diseases(disease_list) -> list[str]:
    """Split a disease_list text into its diseases.

    Input: a text such as "Measles | Mumps | Rubella" (or a missing value). Output: a list of names.
    Example: split_diseases("Measles | Mumps") -> ["Measles", "Mumps"]; split_diseases(None) -> [].
    """
    if not isinstance(disease_list, str):
        return []
    return [x.strip() for x in disease_list.split(config.DISEASE_SEP.strip()) if x.strip()]


def disease_candidate_id(customer_id: str, disease: str) -> str:
    """Identifier of a candidate: the customer and the disease. Example: "K01#Cúm"."""
    return f"{customer_id}#{disease}"


def series_reference_id(patient_regimen_id: str, dose_no: int) -> str:
    """Reference dose of a series in progress: the course of the customer and the dose number.
    Example: series_reference_id("PR01-101-1-1", 2) -> "PR01-101-1-1#2"."""
    return f"{patient_regimen_id}#{int(dose_no)}"


def new_reference_id(customer_id: str, regimen_id: int) -> str:
    """Reference dose of a new disease (dose 1 of a regimen not started). Example: "K01#new#104"."""
    return f"{customer_id}#new#{int(regimen_id)}"


def _known_given_at(m: pd.DataFrame) -> pd.Series:
    """Rows of an anchor x dose table known to be given at the end of the anchor's step_date day."""
    end = m.step_date + pd.Timedelta(days=1)
    given = m.completed_on.notna() & (m.completed_on < end)
    return (given & (m.source.ne("external") | (m.schedule_created_at < end))).fillna(False).astype(bool)


def open_planned_dose_rows(m: pd.DataFrame) -> pd.DataFrame:
    """The open schedule rows of a table of doses with their prediction date: the ONE definition of an open planned-dose row.

    A row is open at the prediction date when it is an internal row (source internal), created on or before the day
    ``real_data_cutoff_date`` (schedule_created_at before the end of that day) and not given on the prediction date
    (completed_on empty or after ``step_date``). expected_date and package_planned_date are never read.
    Input: a table with source, schedule_created_at, completed_on, step_date and real_data_cutoff_date (one row per dose and anchor).
    Output: the rows that are open. Example: a row created 2021-01-05, never given, step_date 2025-10-31 is open.
    """
    s = m[m.source.eq("internal") & (m.schedule_created_at < m.real_data_cutoff_date + pd.Timedelta(days=1))]
    return s[s.completed_on.isna() | (s.completed_on > s.step_date)]


def newest_planned_dose_created_date(open_rows: pd.DataFrame, by: list[str]) -> pd.Series:
    """The creation day of the LATEST open schedule row of each group.

    The newest planned-dose row shows the latest state of the customer's plan; old rows nobody closed must not hide it. Input: the open
    rows (open_planned_dose_rows) and the group columns. Output: a Series indexed by the groups, the latest
    schedule_created_at cut to a day. Example: open rows created 2021-01-05 and 2025-10-10 give 2025-10-10, so on
    2025-10-31 the days since the newest open planned-dose row are 21.
    """
    return open_rows.groupby(by).schedule_created_at.max().dt.normalize()


def _explode_diseases(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(disease=df.disease_list.map(split_diseases))
    return df.explode("disease").dropna(subset=["disease"])


def require_regimen_product(regimen: pd.DataFrame) -> None:
    """Stop when the regimen table has no product_id: the product of the reference dose has ONE definition (clause 3.4).

    The product of a regimen is the vaccine_id most often used in the doses of that regimen over the WHOLE dose history
    (preprocess_inputs.regimen_catalog, which also adds launch_date). A caller that cut the dose history to some customers
    must not compute it again: it uses the catalogued regimen table (data/processed/regimen.parquet, or regimen_catalog on
    the whole history). Raises ValueError when product_id is missing or empty in every row.
    Example: the cleaned regimen table of the real data has product_id empty; require_regimen_product raises on it.
    """
    if "product_id" not in regimen or regimen["product_id"].isna().all():
        raise ValueError("the regimen table has no product_id: pass the catalogued regimen table "
                         "(preprocess_inputs.regimen_catalog on the whole dose history, clause 3.4)")


def _prepare_regimen(regimen: pd.DataFrame) -> pd.DataFrame:
    """The regimen rows used by the candidate rules (is_active no longer exists: the first and last use dates replace it).

    Adds available_from: the first day the regimen is in use = regimen_first_use_date when the table has it, else launch_date (the launch
    plan of preprocess_inputs.regimen_catalog), else regimen_created_at, else empty (always available). Adds stops_from:
    regimen_last_use_date, empty when the table has none. A regimen is in use on day d when available_from <= d and stops_from > d (or empty);
    from stops_from on it has stopped. Adds wait_days: interval_days of the row of the last dose (dose number = n_doses), when it is above 0.
    """
    cols = [c for c in REGIMEN_COLUMNS if c in regimen]
    reg = regimen[cols].copy()
    if "product_id" not in reg:
        reg["product_id"] = pd.NA
    source = next((c for c in ("regimen_first_use_date", "launch_date", "regimen_created_at") if c in regimen), None)
    reg["available_from"] = pd.to_datetime(regimen[source]).dt.normalize() if source else pd.NaT
    reg["stops_from"] = pd.to_datetime(regimen["regimen_last_use_date"]).dt.normalize() if "regimen_last_use_date" in regimen else pd.NaT
    reg = reg.drop_duplicates(["regimen_id", "dose_no"])
    last = reg[reg.dose_no == reg.n_doses].set_index("regimen_id").interval_days
    last = last[last.notna() & (last.astype("Float64") > 0)]
    reg["wait_days"] = reg.regimen_id.map(last.astype("Int64"))
    return reg


def _disease_regimens(reg: pd.DataFrame) -> pd.DataFrame:
    """One row per regimen and disease, from the dose-1 row of each regimen (min_age_days, max_age_days, the launch
    day available_from, the waiting time wait_days after the last dose, product_id, n_doses, interval_days)."""
    first = reg[reg.dose_no == 1].copy()
    return _explode_diseases(first).reset_index(drop=True)


def _candidates_chunk(anchors: pd.DataFrame, doses: pd.DataFrame, reg: pd.DataFrame, birth: pd.Series,
                      c_horizon_days: int = C_HORIZON_DAYS) -> pd.DataFrame:
    """Candidates of a chunk of anchors: one per anchor and per disease with a regimen launched by the anchor's date.

    No rule removes a disease. The old rules are the feature columns, computed from the doses known at the anchor's date.
    ``c_horizon_days`` is kept for the old call signature and is not used."""
    m = anchors.merge(doses, on="customer_id", how="inner")
    known = m[_known_given_at(m)]
    a_cols = anchors[["anchor_id", "customer_id", "step_date"]]
    rd = _disease_regimens(reg)  # regimen x disease, dose 1 rows

    # --- diseases with a launched regimen at each anchor ---------------------------------------------------
    in_use = rd[["disease", "available_from", "stops_from"]]
    dates = pd.DataFrame({"step_date": a_cols.step_date.unique()}).merge(in_use, how="cross")
    dates = dates[(dates.available_from.isna() | (dates.available_from <= dates.step_date))
                  & (dates.stops_from.isna() | (dates.stops_from > dates.step_date))]
    grid = a_cols.merge(dates[["step_date", "disease"]].drop_duplicates(), on="step_date")  # a disease needs a regimen in use on the day
    grid["age"] = (grid.step_date - grid.customer_id.map(birth)).dt.days

    # --- features of the age ranges and the reference dose of regimens launched by the anchor's date ----------
    c = grid[["anchor_id", "disease", "step_date", "age"]].merge(rd, on="disease")
    c = c[(c.available_from.isna() | (c.available_from <= c.step_date)) & (c.stops_from.isna() | (c.stops_from > c.step_date))]
    c["in_range"] = (c.age >= c.min_age_days) & (c.age <= c.max_age_days)
    c["older"] = c.age > c.max_age_days
    stats = c.groupby(["anchor_id", "disease"]).agg(
        is_within_launched_age_range=("in_range", "any"), is_older_than_every_max_age=("older", "all"),
        youngest_min_age=("min_age_days", "min"), has_waiting_time_regimen=("wait_days", lambda x: bool(x.notna().any()))
    ).reset_index()
    # reference regimen for a disease without a series in progress: the regimen whose age range holds the customer
    # (largest minimum age first); else the one with the smallest minimum age (customer too young); else the one with the
    # largest maximum age (customer too old). Ties: the lowest regimen_id.
    c["_prio"] = np.where(c.in_range, 0, np.where(c.age < c.min_age_days, 1, 2))
    c["_rank"] = np.where(c.in_range, -c.min_age_days.astype(float),
                          np.where(c.age < c.min_age_days, c.min_age_days.astype(float), -c.max_age_days.astype(float)))
    ref = c.sort_values(["anchor_id", "disease", "_prio", "_rank", "regimen_id"], kind="stable").drop_duplicates(
        ["anchor_id", "disease"])[["anchor_id", "disease", "regimen_id", "product_id", "n_doses", "interval_days",
                                   "min_age_days", "max_age_days"]]

    # --- history of each disease: doses received, last dose, completed ----------------------------------------
    reg_dis = _explode_diseases(reg.drop_duplicates("regimen_id")[["regimen_id", "disease_list"]])[["regimen_id", "disease"]]
    reg_meta = reg.drop_duplicates("regimen_id")[["regimen_id", "n_doses", "wait_days"]].rename(
        columns={"n_doses": "regimen_n_doses"})
    kd = known[["anchor_id", "regimen_id", "dose_no", "completed_on"]].merge(reg_dis, on="regimen_id").merge(
        reg_meta, on="regimen_id", how="left")
    kd["_done"] = kd.dose_no >= kd.regimen_n_doses
    kd = kd.sort_values(["anchor_id", "disease", "completed_on", "dose_no"])
    hist = kd.groupby(["anchor_id", "disease"]).agg(
        n_doses_received=("dose_no", "size"), is_completed_regimen=("_done", "any"), last_on=("completed_on", "max"),
    ).reset_index()
    last_row = kd.drop_duplicates(["anchor_id", "disease"], keep="last")[["anchor_id", "disease", "wait_days"]]
    hist = hist.merge(last_row, on=["anchor_id", "disease"], how="left")

    # --- series in progress: the next dose of each unfinished regimen course; the earliest due per disease -------
    last = known.sort_values(["anchor_id", "patient_regimen_id", "dose_no", "completed_on"]).groupby(
        ["anchor_id", "patient_regimen_id"]).tail(1)
    b = last[["anchor_id", "patient_regimen_id", "regimen_id", "dose_no", "completed_on"]].merge(
        reg[["regimen_id", "dose_no", "n_doses", "interval_days"]].rename(columns={"interval_days": "prev_interval"}),
        on=["regimen_id", "dose_no"], how="inner")
    b = b[b.dose_no < b.n_doses].drop(columns="n_doses")
    b = b.assign(dose_no=b.dose_no + 1).merge(
        reg[["regimen_id", "dose_no", "product_id", "n_doses", "interval_days", "min_age_days", "max_age_days", "disease_list"]],
        on=["regimen_id", "dose_no"], how="inner")
    b["is_interval_missing"] = b.prev_interval.isna()
    b["due_date"] = b.completed_on + pd.to_timedelta(b.prev_interval.astype("Float64").astype(float), unit="D")
    b["reference_dose_id"] = [series_reference_id(p, k) for p, k in zip(b.patient_regimen_id, b.dose_no)]
    b = _explode_diseases(b)
    b = b.assign(_due=b.due_date.map(lambda x: x.toordinal() if pd.notna(x) else 10 ** 9)).sort_values(
        ["anchor_id", "disease", "_due", "regimen_id"], kind="stable").drop_duplicates(["anchor_id", "disease"])
    b = b[["anchor_id", "disease", "patient_regimen_id", "regimen_id", "dose_no", "product_id", "n_doses", "interval_days",
           "min_age_days", "max_age_days", "due_date", "is_interval_missing", "reference_dose_id"]]

    # --- schedule rows created by the cut-off for a dose not given by step_date ------------------------------------
    s = open_planned_dose_rows(m)[["anchor_id", "regimen_id", "schedule_created_at"]].merge(reg_dis, on="regimen_id")
    planned = newest_planned_dose_created_date(s, ["anchor_id", "disease"]).rename("_newest_planned_dose_created").reset_index()

    # --- assemble ---------------------------------------------------------------------------------------------
    out = grid.merge(stats, on=["anchor_id", "disease"], how="left").merge(
        hist, on=["anchor_id", "disease"], how="left").merge(planned, on=["anchor_id", "disease"], how="left")
    out = out.merge(b, on=["anchor_id", "disease"], how="left", suffixes=("", "_s"))
    out = out.merge(ref, on=["anchor_id", "disease"], how="left", suffixes=("", "_r"))
    has_series = out.reference_dose_id.notna()
    for col in ("regimen_id", "product_id", "n_doses", "interval_days", "min_age_days", "max_age_days"):
        out[col] = np.where(has_series, out[col], out[col + "_r"])
    # the reference dose of a disease without a series in progress is dose 1 of the reference regimen
    out["dose_no"] = np.where(has_series, out.dose_no, 1)
    never = out.n_doses_received.isna()
    out["n_doses_received"] = out.n_doses_received.fillna(0).astype("int64")
    out["is_completed_regimen"] = out.is_completed_regimen.fillna(False).astype(bool)
    out["candidate_kind"] = np.where(has_series, "series_in_progress", np.where(never, "new_disease", "no_series_open"))
    out["is_interval_missing"] = out.is_interval_missing.fillna(False).astype(bool)
    own = ~has_series
    ref_id = [new_reference_id(k, r) for k, r in zip(out.customer_id, out.regimen_id.fillna(0).astype(int))]
    out["reference_dose_id"] = np.where(has_series, out.reference_dose_id, ref_id)
    out["patient_regimen_id"] = np.where(has_series, out.patient_regimen_id, pd.NA)
    # due date: next dose of a series in progress; dose 1 at the youngest minimum age for a disease never received
    first_due = out.customer_id.map(birth) + pd.to_timedelta(out.youngest_min_age.fillna(0).astype(int), unit="D")
    out["due_date"] = out.due_date.where(has_series, first_due.where(never, pd.NaT))
    out["has_open_planned_dose"] = out._newest_planned_dose_created.notna().astype("int8")
    out["open_planned_dose_age_days"] = (out.step_date - out._newest_planned_dose_created).dt.days.astype("Int64")
    out["days_since_last_dose"] = (out.step_date - out.last_on).dt.days.astype("Int64")
    out["waiting_time_end_date"] = out.last_on + pd.to_timedelta(out.wait_days.astype("Float64").astype(float), unit="D")
    out["has_waiting_time_regimen"] = out.has_waiting_time_regimen.fillna(False).astype(bool)
    out["is_within_launched_age_range"] = out.is_within_launched_age_range.fillna(False).astype(bool)
    out["is_older_than_every_max_age"] = out.is_older_than_every_max_age.fillna(False).astype(bool)
    out = out.merge(anchors[["anchor_id", "spell_start_date"]], on="anchor_id", how="left")
    out["days_until_due_date"] = (out.due_date - out.spell_start_date).dt.days  # empty when there is no due date
    out["candidate_id"] = [disease_candidate_id(k, d) for k, d in zip(out.customer_id, out.disease)]
    return out


def candidates_at(dose_history: pd.DataFrame, regimen: pd.DataFrame, customer: pd.DataFrame,
                  anchors: pd.DataFrame, chunk: int = ANCHOR_CHUNK,
                  c_horizon_days: int = C_HORIZON_DAYS) -> pd.DataFrame:
    """One candidate per anchor and per disease that has a regimen launched by the anchor's date.

    No rule removes a disease; the old rules are feature columns, computed only from the doses known at the anchor's date.
    Input:
    - dose_history (part 2), regimen (part 2; optional launch_date and product_id, see
      preprocess_inputs.regimen_catalog), customer (part 2, needs customer_id and birth_date);
    - anchors: one row per anchor with anchor_id, customer_id, step_date (doses given by the end of this day
      are known; doses given elsewhere only once entered), real_data_cutoff_date (schedule rows created by the end
      of this day count as planned-dose rows; only the creation date is read) and spell_start_date (days_until_due_date is
      counted from it, normally the start of the waiting spell).
    c_horizon_days: not used any more (kept so old calls still work).
    Output: anchor_id, customer_id, CANDIDATE_COLUMNS and STATE_CANDIDATE_EXTRA, one row per anchor and disease.
    candidate_kind is series_in_progress (the next dose of an unfinished regimen course), new_disease (the customer
    never received the disease) or no_series_open (received, nothing in progress). The reference dose is the next
    dose of the series, or dose 1 of the regimen whose age range holds the customer.
    Example: a child with dose 1 of a 3-dose regimen (interval 30 days) on 2025-09-01 at anchor 2025-09-01: the
    diseases of that regimen are series_in_progress, due 2025-10-01 (days_until_due_date 30); every other launched
    disease is new_disease, due at the youngest minimum age of its regimens.
    """
    reg = _prepare_regimen(regimen)
    doses = _doses(dose_history)
    doses = doses[doses.customer_id.isin(anchors.customer_id)]
    birth = customer.drop_duplicates("customer_id").set_index("customer_id").birth_date
    anchors = anchors[["anchor_id", "customer_id", "step_date", "real_data_cutoff_date", "spell_start_date"]].copy()
    for col in ("step_date", "real_data_cutoff_date", "spell_start_date"):
        anchors[col] = pd.to_datetime(anchors[col]).dt.normalize()
    parts = [_candidates_chunk(anchors.iloc[i:i + chunk], doses, reg, birth, c_horizon_days)
             for i in range(0, len(anchors), chunk)] or [_candidates_chunk(anchors, doses, reg, birth, c_horizon_days)]
    out = pd.concat(parts, ignore_index=True)
    cols = ["anchor_id", "customer_id", *CANDIDATE_COLUMNS, *STATE_CANDIDATE_EXTRA]
    out = out[cols].astype({"regimen_id": "Int64", "dose_no": "Int64", "n_doses": "Int64",
                            "interval_days": "Int64", "min_age_days": "Int64", "max_age_days": "Int64",
                            "days_until_due_date": "Int64", "product_id": "Int64", "n_doses_received": "Int64",
                            "open_planned_dose_age_days": "Int64"})
    return out.sort_values(["anchor_id", "candidate_kind", "regimen_id", "candidate_id"]).reset_index(drop=True)


def candidate_doses(dose_history: pd.DataFrame, regimen: pd.DataFrame, customer: pd.DataFrame,
                    origin: pd.Timestamp) -> pd.DataFrame:
    """Candidates of every tracked customer at the end of ``origin`` (a required argument, clause 1.2).

    A thin wrapper of candidates_at (one anchor per tracked customer, c_horizon_days 0), so that the rules
    exist once. Adds origin, disease_list of the reference dose and days_overdue (origin minus due date;
    negative = not due yet). Example: a series_in_progress candidate due 2025-10-01 at origin 2025-10-31
    has days_overdue 30.
    """
    origin = pd.Timestamp(origin).normalize()
    tracked = tracked_customers(dose_history, origin)
    anchors = pd.DataFrame({"anchor_id": tracked.astype(str), "customer_id": tracked, "step_date": origin,
                            "real_data_cutoff_date": origin, "spell_start_date": origin})
    out = candidates_at(dose_history, regimen, customer, anchors, c_horizon_days=0)
    names = regimen.drop_duplicates("regimen_id").set_index("regimen_id").disease_list
    out["disease_list"] = out.regimen_id.map(names)
    out["origin"] = origin
    out["days_overdue"] = (origin - out.due_date).dt.days
    return out.drop(columns="anchor_id").reset_index(drop=True)


@dataclass(frozen=True)
class CustomerState:
    """What is known about one customer at the end of the day ``step_date`` (clause 3.5).

    Fields:
    - customer_id, birth_date;
    - step_date: end of this day; nothing later is known;
    - static: profile facts (sex, province_name, strata_id, sample_weight, first_visit_date, customer_type_at_step_date);
    - visits: VISIT_COLUMNS, one row per visit known at step_date (simulated visits have
      is_entered_before_origin False);
    - last_provider_visit: date of the last visit at the provider (start of the open waiting spell), or None;
    - days_waited: days from last_provider_visit to step_date;
    - candidates: one row per disease (CANDIDATE_COLUMNS and STATE_CANDIDATE_EXTRA);
      days_until_due_date is counted from last_provider_visit;
    - started_regimen_ids, covered_diseases: regimens started and diseases already received (information; the
      candidate rules read the doses);
    - doses: every dose known given at step_date (STATE_DOSE_COLUMNS), with the due date it had from the
      previous dose of its course; update_candidates rebuilds the candidates from them;
    - real_data_cutoff_date: the last day whose real data may be used (the step date step_date moves forward with the
      predicted visits, this date does not; clause 3.6);
    - first_package_date, first_single_date: first purchases known (real ones on or before the cut-off date, then
      the predicted visits); static["customer_type_at_step_date"] is computed from them at step_date;
    - open_package_rows: OPEN_PACKAGE_ROW_COLUMNS, the package rows still unused (each used once).
    Example: CustomerState("K01", step_date=2025-10-31, ..., last_provider_visit=2025-09-01, days_waited=60, ...).
    """

    customer_id: str
    step_date: pd.Timestamp
    birth_date: pd.Timestamp
    static: dict
    visits: pd.DataFrame
    last_provider_visit: pd.Timestamp | None
    days_waited: int
    candidates: pd.DataFrame
    started_regimen_ids: frozenset = field(default_factory=frozenset)
    covered_diseases: frozenset = field(default_factory=frozenset)
    doses: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=list(STATE_DOSE_COLUMNS)))
    real_data_cutoff_date: pd.Timestamp | None = None
    first_package_date: pd.Timestamp = pd.NaT
    first_single_date: pd.Timestamp = pd.NaT
    open_package_rows: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=list(OPEN_PACKAGE_ROW_COLUMNS)))


def update_candidates(state: CustomerState, visit_date, given_candidate_ids, regimen: pd.DataFrame,
                      source: str = "provider", c_horizon_days: int = C_HORIZON_DAYS) -> CustomerState:
    """Move a customer state forward after a real or a predicted visit (clause 3.5). Pure: returns a new state.

    Input: the state before the visit; visit_date (on or after state.step_date); the candidate_ids given at the
    visit (disease candidates; unknown ids raise ValueError); the regimen table (part 2, as given to
    candidates_at); source "provider" or "external".
    Steps, with the rules of candidates_at (one copy of the rules):
    1. each given candidate is a dose of its reference dose; two diseases with the same reference dose are one
       dose (a 6-in-1 vial is one dose) and every disease of that regimen counts as received;
    2. the doses are added to state.doses (a new simulated course for a new_disease or no_series_open dose, with
       patient_regimen_id "<customer_id>#sim#<regimen_id>#<yyyymmdd>");
    3. the visit row is added (is_entered_before_origin False);
    4. the candidates are rebuilt with candidates_at from all known doses at visit_date, keeping has_open_planned_dose
       of the reference doses that are still candidates;
    5. a provider visit sets last_provider_visit = visit_date and days_waited = 0 and counts days_until_due_date
       from it; an external visit leaves the waiting spell open (clause 3.2).
    source="external" is only for replaying real history; simulated visits are provider visits.
    Example: state with candidate "K01#Cúm" (reference dose dose 2 of a regimen, interval 30 days): giving it on
    2025-09-05 makes dose 3 the candidate, due 2025-10-05.
    """
    if source not in ("provider", "external"):
        raise ValueError(f"source must be provider or external, not {source!r}")
    require_regimen_product(regimen)
    visit_date = pd.Timestamp(visit_date).normalize()
    if visit_date < state.step_date:
        raise ValueError(f"visit_date {visit_date.date()} is before the state's step_date {state.step_date.date()}")
    given_ids = list(dict.fromkeys(given_candidate_ids))
    cands = state.candidates
    unknown = set(given_ids) - set(cands.candidate_id)
    if unknown:
        raise ValueError(f"candidate ids not in the state: {sorted(unknown)}")
    reg = _prepare_regimen(regimen)
    given = cands[cands.candidate_id.isin(given_ids)]
    units = given.drop_duplicates("reference_dose_id")
    provider = source == "provider"

    new_doses = pd.DataFrame({
        "patient_regimen_id": [p if k == "series_in_progress" and pd.notna(p) else
                               f"{state.customer_id}#sim#{int(r)}#{visit_date:%Y%m%d}"
                               for p, k, r in zip(units.patient_regimen_id, units.candidate_kind, units.regimen_id)],
        "regimen_id": units.regimen_id.to_numpy(), "dose_no": units.dose_no.to_numpy(),
        "vaccine_id": units.product_id.to_numpy(), "completed_on": visit_date,
        "source": "internal" if provider else "external", "due_date": units.due_date.to_numpy()})
    all_doses = pd.concat([state.doses, new_doses], ignore_index=True)[list(STATE_DOSE_COLUMNS)] \
        if len(new_doses) else state.doses
    reg_dis = reg.drop_duplicates("regimen_id").set_index("regimen_id").disease_list
    started = set(state.started_regimen_ids) | {int(r) for r in units.regimen_id}
    covered = set(state.covered_diseases)
    for r in units.regimen_id:
        covered.update(split_diseases(reg_dis.get(int(r))))

    # the visit row
    prev = state.visits.visit_date.max() if len(state.visits) else pd.NaT
    visit = {"customer_id": state.customer_id, "visit_date": visit_date, "visit_index": len(state.visits) + 1,
             "source": source, "vaccine_ids": sorted({int(x) for x in units.product_id.dropna()}),
             "diseases": sorted({d for r in units.regimen_id for d in split_diseases(reg_dis.get(int(r)))}),
             "n_doses": len(units),
             "days_since_previous_visit": (visit_date - prev).days if pd.notna(prev) else pd.NA,
             "entered_in_system_date": visit_date, "is_entered_before_origin": False}
    visits = pd.concat([state.visits, pd.DataFrame([visit])], ignore_index=True)[list(VISIT_COLUMNS)]

    # rebuild the candidates from every known dose
    last = visit_date if provider else state.last_provider_visit
    ref = visit_date if provider else (state.last_provider_visit if state.last_provider_visit is not None else visit_date)
    dh = all_doses.assign(dose_id=lambda x: "s" + x.index.astype(str), customer_id=state.customer_id,
                          schedule_created_at=lambda x: x.completed_on)
    dh = dh.reindex(columns=list(DOSE_COLUMNS))
    anchors = pd.DataFrame([{"anchor_id": "0", "customer_id": state.customer_id, "step_date": visit_date,
                             "real_data_cutoff_date": visit_date, "spell_start_date": ref}])
    cust = pd.DataFrame({"customer_id": [state.customer_id], "birth_date": [state.birth_date]})
    out = candidates_at(dh, regimen, cust, anchors, c_horizon_days=c_horizon_days)
    given_diseases = {d for r in units.regimen_id for d in split_diseases(reg_dis.get(int(r)))}
    old = cands[(cands.has_open_planned_dose == 1) & ~cands.disease.isin(given_diseases)].set_index("disease")
    created = (state.step_date - pd.to_timedelta(old.open_planned_dose_age_days.astype(float), unit="D")).to_dict()
    created = pd.to_datetime(out.disease.map(created))
    out["has_open_planned_dose"] = created.notna().astype("int8")
    out["open_planned_dose_age_days"] = (visit_date - created).dt.days.astype("Int64")
    out = out[[*CANDIDATE_COLUMNS, *STATE_CANDIDATE_EXTRA]]
    # the customer type: every given dose is a purchase, package if an unused open package row of one of its
    # diseases exists (each row once, the oldest schedule_created_at first), else single (clause 3.6)
    open_rows, first_package, first_single = state.open_package_rows, state.first_package_date, state.first_single_date
    for regimen_id in units.regimen_id:
        unit_diseases = set(split_diseases(reg_dis.get(int(regimen_id))))
        usable = open_rows[open_rows.disease.isin(unit_diseases)].sort_values(["schedule_created_at", "dose_id"])
        if len(usable):
            open_rows = open_rows[open_rows.dose_id != usable.dose_id.iloc[0]]
            first_package = visit_date if pd.isna(first_package) else first_package
        else:
            first_single = visit_date if pd.isna(first_single) else first_single
    static = {**state.static, "customer_type_at_step_date": groups.customer_type_at(
        pd.Series([first_package]), pd.Series([first_single]), visit_date).iloc[0]}
    waited = 0 if provider else ((visit_date - last).days if last is not None else 0)
    return replace(state, step_date=visit_date, visits=visits, last_provider_visit=last, days_waited=waited,
                   candidates=out, started_regimen_ids=frozenset(started), covered_diseases=frozenset(covered),
                   doses=all_doses, static=static, open_package_rows=open_rows,
                   first_package_date=first_package, first_single_date=first_single)


# ---------------------------------------------------------------------------------------------------
# Builders of the numeric version (src/schedpred/due_dates_numeric.py needs only numpy; these need pandas, run on the Mac)
# ---------------------------------------------------------------------------------------------------
def numeric_regimen_tables(regimen: pd.DataFrame, reference_day: pd.Timestamp):
    """The regimen rules as number tables for due_dates_numeric, with days counted from ``reference_day``.

    Input: the regimen table as given to candidates_at (optional launch_date and product_id); reference_day (day 0, normally
    the forecast origin; a required argument). Output: (RegimenTables, disease_names): disease_names is the sorted list of
    diseases, the position of a disease is its column number in every numeric array.
    Example: regimens 1 (disease A, 3 doses) and 2 (disease B) give disease_matrix [[True, False], [False, True]].
    """
    from schedpred import due_dates_numeric as dn

    require_regimen_product(regimen)
    reg = _prepare_regimen(regimen)
    day0 = pd.Timestamp(reference_day).normalize()

    def day(value) -> int:
        return dn.NA_DAY if pd.isna(value) else int((pd.Timestamp(value).normalize() - day0).days)

    def number(value) -> int:
        return dn.NA_DAY if pd.isna(value) else int(value)

    first = reg[reg.dose_no == 1].drop_duplicates("regimen_id").sort_values("regimen_id").reset_index(drop=True)
    diseases = sorted({d for text in first.disease_list for d in split_diseases(text)})
    n_regimens, n_diseases = len(first), len(diseases)
    index = {int(r): i for i, r in enumerate(first.regimen_id)}
    matrix = np.zeros((n_regimens, n_diseases), dtype=bool)
    for i, text in enumerate(first.disease_list):
        for d in split_diseases(text):
            matrix[i, diseases.index(d)] = True
    n_columns = int(reg.dose_no.max())
    shape = (n_regimens, n_columns)
    exists = np.zeros(shape, dtype=bool)
    arrays = {name: np.full(shape, dn.NA_DAY, dtype=np.int64) for name in ("interval_days", "product_id", "min_age_days", "max_age_days")}
    for r in reg.itertuples(index=False):
        i, k = index[int(r.regimen_id)], int(r.dose_no) - 1
        exists[i, k] = True
        arrays["interval_days"][i, k] = number(r.interval_days)
        arrays["product_id"][i, k] = number(r.product_id)
        arrays["min_age_days"][i, k] = number(r.min_age_days)
        arrays["max_age_days"][i, k] = number(r.max_age_days)
    available = np.array([day(v) for v in first.available_from], dtype=np.int64)
    stops = np.array([day(v) for v in first.stops_from], dtype=np.int64)
    wait = np.array([0 if pd.isna(w) else int(w) for w in first.wait_days], dtype=np.int64)
    tables = dn.RegimenTables(
        regimen_id=first.regimen_id.astype("int64").to_numpy(), n_doses=first.n_doses.astype("int64").to_numpy(),
        available_from=available, wait_days=wait, stops_from=stops, disease_matrix=matrix, dose_exists=exists,
        **arrays)
    return tables, diseases


def numeric_state_of(state: "CustomerState", tables, disease_names: list[str], reference_day: pd.Timestamp):
    """The numeric twin (due_dates_numeric.NumericState) of a CustomerState, days counted from ``reference_day``.

    Input: the state, the tables and disease_names of numeric_regimen_tables, reference_day (the same day 0). Output:
    (NumericState, course_names): course_names[i] is the patient_regimen_id of course number i. The candidates of the numeric
    state are computed with candidates_numeric from the doses, not copied from state.candidates.
    Example: a state with two known doses of one course gives dose_course [0, 0].
    """
    from schedpred import due_dates_numeric as dn

    day0 = pd.Timestamp(reference_day).normalize()

    def day(value) -> int:
        return dn.NA_DAY if pd.isna(value) else int((pd.Timestamp(value).normalize() - day0).days)

    regimen_row = {int(r): i for i, r in enumerate(tables.regimen_id)}
    doses = state.doses
    course_names = list(dict.fromkeys(doses.patient_regimen_id.astype(str)))
    course_index = {c: i for i, c in enumerate(course_names)}
    dose_regimen = np.array([regimen_row[int(r)] for r in doses.regimen_id], dtype=np.int64)
    dose_no = doses.dose_no.astype("int64").to_numpy()
    dose_day = np.array([day(d) for d in doses.completed_on], dtype=np.int64)
    dose_course = np.array([course_index[str(c)] for c in doses.patient_regimen_id], dtype=np.int64)
    planned = np.full(len(disease_names), dn.NA_DAY, dtype=np.int64)
    old = state.candidates[state.candidates.has_open_planned_dose == 1]
    for d, age in zip(old.disease, old.open_planned_dose_age_days):
        planned[disease_names.index(d)] = day(state.step_date) - int(age)
    rows = state.open_package_rows
    ranks = {x: i for i, x in enumerate(sorted(rows.dose_id.unique()))}
    package_disease = np.array([disease_names.index(d) for d in rows.disease], dtype=np.int64)
    package_created = np.array([day(d) for d in rows.schedule_created_at], dtype=np.int64)
    package_row = np.array([ranks[x] for x in rows.dose_id], dtype=np.int64)
    step_date, birth = day(state.step_date), day(state.birth_date)
    last = day(state.last_provider_visit)
    candidates = dn.candidates_numeric(tables, birth, step_date, last, dose_regimen, dose_no, dose_day, dose_course, planned)
    numeric = dn.NumericState(
        step_day=step_date, last_provider_day=last, birth_day=birth, real_data_cutoff_day=day(state.real_data_cutoff_date),
        dose_regimen=dose_regimen, dose_no=dose_no, dose_day=dose_day, dose_course=dose_course,
        planned_dose_created_day=planned, first_package_day=day(state.first_package_date),
        first_single_day=day(state.first_single_date), package_disease=package_disease, package_created_day=package_created,
        package_row=package_row, candidates=candidates)
    return numeric, course_names
