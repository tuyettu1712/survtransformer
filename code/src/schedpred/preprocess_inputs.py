"""Shared model inputs (data contract part 3): vaccine_disease, visits, spells, candidates, customer states.

Built only from the cleaned tables of part 2. Every builder takes the forecast origin and the training
window as explicit arguments (clause 1.2), so nothing after the origin leaks into training rows.

- vaccine_disease (clause 3.1): one row per product and disease, with the number of doses.
- visits (clause 3.2): one row per customer and visit date; only provider visits open and end a spell.
- spells (clause 3.3): waiting spells from one provider visit to the next. A spell open at the origin gives
  a censored training row and a complete test row. A spell already open at the start of the training
  window keeps its training row, with days_before_training_start = days from its start to the window start (the person-day
  rows start there, as in delay_pairs of due_dates.py).
- candidates (clause 3.4): one candidate per spell and disease, built by due_dates.candidates_at with the same
  rules as update_candidates. has_open_planned_dose uses schedule rows created by the end of the spell's start day for
  training rows and by the origin for test rows; is_given_at_next_visit (the label: the disease was given at
  the visit that ends the spell, whatever the regimen or product) is filled for training rows only.
- regimen_catalog, launch_plan: the product and the launch date of every regimen,
  computed once on the whole dose history.
- visits_entered_by: the visits that are in the system on a given day (entered_in_system_date).
- build_states: one due_dates.CustomerState per customer with a spell open at the origin.

Run on data: scripts/preprocess_inputs_run.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from schedpred import config, due_dates, groups

DAY = pd.Timedelta(days=1)
MAX_DAYS = 730  # longest duration observed day by day; 731 means "later"
LATER = 731

# Columns of the part 3 tables (Appendix A of the data contract, plus days_before_training_start in spells and
# is_interval_missing in candidates). schema.py holds the same columns.
PART3_COLUMNS = {
    "vaccine_disease": ("vaccine_id", "disease", "n_doses"),
    "visits": due_dates.VISIT_COLUMNS,
    "spells": ("customer_id", "spell_id", "start_date", "end_date", "duration_days", "event", "split",
               "days_waited_at_origin", "days_before_training_start", "sample_weight"),
    "candidates": ("spell_id", "candidate_id", "disease", "regimen_id", "dose_no", "product_id", "candidate_kind",
                   "has_open_planned_dose", "open_planned_dose_age_days", "due_date", "days_until_due_date", "is_given_at_next_visit",
                   "is_interval_missing", "reference_dose_id", "is_completed_regimen", "n_doses_received",
                   "days_since_last_dose", "is_within_launched_age_range", "is_older_than_every_max_age",
                   "has_waiting_time_regimen", "waiting_time_end_date"),
}
# Columns not yet in schema.py (none now).
PENDING_IN_SCHEMA: dict = {}


def _given(dose_history: pd.DataFrame, data_end: pd.Timestamp) -> pd.DataFrame:
    d = dose_history
    return d[d.completed_on.notna() & (d.completed_on <= pd.Timestamp(data_end))]


def vaccine_disease(dose_history: pd.DataFrame, data_end: pd.Timestamp) -> pd.DataFrame:
    """Which diseases each product protects against (clause 3.1), with no dropping rule.

    Input: dose_history (part 2); data_end, the last day of data used. Output: vaccine_id, disease, n_doses
    = number of given doses of that product whose disease_list contains the disease.
    Example: 10 doses of product 1031 with "Measles | Mumps | Rubella" -> rows (1031, Measles, 10),
    (1031, Mumps, 10), (1031, Rubella, 10).
    """
    g = _given(dose_history, data_end)
    g = g[g.vaccine_id.notna()][["vaccine_id", "disease_list"]]
    g = g.assign(disease=g.disease_list.map(due_dates.split_diseases)).explode("disease").dropna(subset=["disease"])
    out = g.groupby(["vaccine_id", "disease"]).size().rename("n_doses").reset_index()
    return out.astype({"vaccine_id": "Int64", "n_doses": "int64"}).sort_values(["vaccine_id", "disease"]).reset_index(
        drop=True)


def visits(dose_history: pd.DataFrame, origin: pd.Timestamp, data_end: pd.Timestamp) -> pd.DataFrame:
    """One row per customer and visit date (clause 3.2), up to data_end.

    A date with at least one dose at the provider is a provider visit, otherwise external.
    entered_in_system_date: the day the visit is in the system: the visit date for a provider visit, the
    later of the visit date and the earliest entry date (schedule_created_at) of its doses for an external visit.
    is_entered_before_origin: entered_in_system_date is on or before the origin day.
    Example: doses on 2025-10-01 given elsewhere and entered on 2025-11-05 -> source external,
    entered_in_system_date 2025-11-05, is_entered_before_origin False at origin 2025-10-31.
    """
    origin = pd.Timestamp(origin).normalize()
    g = _given(dose_history, data_end)[["customer_id", "completed_on", "source", "vaccine_id", "disease_list",
                                        "schedule_created_at"]].copy()
    g["visit_date"] = g.completed_on.dt.normalize()
    g["internal"] = g.source.eq("internal")
    g["diseases"] = g.disease_list.map(due_dates.split_diseases)
    keys = ["customer_id", "visit_date"]
    agg = g.groupby(keys).agg(internal=("internal", "any"), n_doses=("internal", "size"),
                              created=("schedule_created_at", "min"))
    agg["vaccine_ids"] = g.dropna(subset=["vaccine_id"]).groupby(keys).vaccine_id.agg(
        lambda s: sorted({int(x) for x in s}))
    agg["diseases"] = g.groupby(keys).diseases.agg(lambda s: sorted({d for xs in s for d in xs}))
    v = agg.reset_index()
    # plain Python lists in object columns, so the parquet file has no pandas extension type in its
    # metadata (pd.read_parquet failed on list<string>[pyarrow])
    v["vaccine_ids"] = pd.Series([[int(i) for i in x] if isinstance(x, list) else [] for x in v.vaccine_ids],
                                 index=v.index, dtype=object)
    v["diseases"] = pd.Series([[str(d) for d in x] for x in v.diseases], index=v.index, dtype=object)
    v["customer_id"] = v.customer_id.astype(object)
    v["source"] = np.where(v.internal, "provider", "external")
    end = origin + DAY
    # a dose given elsewhere is in the system from the later of the day it was given and the day its row was created (a row created
    # before the dose date does not make a future dose known)
    v["entered_in_system_date"] = pd.to_datetime(np.where(v.internal, v.visit_date, np.maximum(v.visit_date, v.created.dt.normalize())))
    v["is_entered_before_origin"] = (v.entered_in_system_date < end).astype(bool)
    v = v.sort_values(keys)
    v["visit_index"] = v.groupby("customer_id").cumcount() + 1
    v["days_since_previous_visit"] = v.groupby("customer_id").visit_date.diff().dt.days.astype("Int64")
    return v[list(due_dates.VISIT_COLUMNS)].reset_index(drop=True)


def visits_entered_by(visit_table: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """The visits that are in the system at the end of ``date``: entered_in_system_date on or before that day
    (and, for a visit, a visit date on or before it). The one filter every model uses for history features.

    Input: a visits table (part 3, with entered_in_system_date); date, a required day. Output: the same
    columns, the rows that qualify. Example: an external visit on 2025-06-02 entered on 2026-01-15 is not
    in visits_entered_by(visits, 2025-10-31).
    """
    end = pd.Timestamp(date).normalize() + DAY
    keep = (visit_table.entered_in_system_date < end) & (visit_table.visit_date < end)
    return visit_table[keep].reset_index(drop=True)


def spells(visit_table: pd.DataFrame, customer: pd.DataFrame, origin: pd.Timestamp, train_start: pd.Timestamp,
           data_end: pd.Timestamp) -> pd.DataFrame:
    """Waiting spells from one provider visit to the next (clause 3.3).

    Training rows: spells that overlap [train_start, origin]; they end at the next provider visit if it is on
    or before the origin (event 1), otherwise they are censored at the origin (event 0). days_before_training_start = days from
    the start to train_start when the spell started before train_start, else 0; spells already longer than
    730 days at train_start are left out. Test rows: spells open at the origin that started at most 730 days
    before it; they end at the next provider visit if on or before data_end, else are censored at data_end.
    duration_days over 730 becomes 731 with event 0. spell_id = "<customer_id>#<start yyyymmdd>#<split>".
    Example: last visit 2025-09-01, next 2025-12-10, origin 2025-10-31 -> training row 60 days, event 0;
    test row 100 days, event 1, days_waited_at_origin 60.
    """
    origin, train_start, data_end = (pd.Timestamp(x).normalize() for x in (origin, train_start, data_end))
    pv = visit_table[visit_table.source.eq("provider")][["customer_id", "visit_date"]].sort_values(
        ["customer_id", "visit_date"])
    pv = pv.assign(next_visit=pv.groupby("customer_id").visit_date.shift(-1)).rename(columns={"visit_date": "start"})
    weight = customer.drop_duplicates("customer_id").set_index("customer_id").sample_weight

    def finish(df: pd.DataFrame, end: pd.Timestamp, split: str) -> pd.DataFrame:
        seen = df.next_visit.notna() & (df.next_visit <= end)
        df = df.assign(end_date=df.next_visit.where(seen, end), event=seen.astype("int8"))
        df["duration_days"] = (df.end_date - df.start).dt.days
        late = df.duration_days > MAX_DAYS
        df.loc[late, "duration_days"] = LATER
        df.loc[late, "event"] = 0
        df["split"] = split
        df["spell_id"] = df.customer_id + "#" + df.start.dt.strftime("%Y%m%d") + "#" + split
        return df[df.duration_days >= 1]

    tr = pv[(pv.start <= origin) & (pv.next_visit.isna() | (pv.next_visit > train_start))]
    tr = tr.assign(days_before_training_start=(train_start - tr.start).dt.days.clip(lower=0))
    tr = finish(tr[tr.days_before_training_start <= MAX_DAYS], origin, "train")
    tr = tr[tr.days_before_training_start < tr.duration_days.where(tr.duration_days < LATER, MAX_DAYS + 1)]
    tr["days_waited_at_origin"] = pd.NA

    te = pv[(pv.start <= origin) & (pv.next_visit.isna() | (pv.next_visit > origin))
            & ((origin - pv.start).dt.days <= MAX_DAYS)]
    te = finish(te.assign(days_before_training_start=0), data_end, "test")
    te["days_waited_at_origin"] = (origin - te.start).dt.days

    out = pd.concat([tr, te], ignore_index=True).rename(columns={"start": "start_date"})
    out["sample_weight"] = out.customer_id.map(weight)
    out = out.astype({"duration_days": "int64", "event": "int8", "days_before_training_start": "int64",
                      "days_waited_at_origin": "Int64"})
    return out[list(PART3_COLUMNS["spells"])].sort_values(["customer_id", "start_date", "split"]).reset_index(
        drop=True)


def open_planned_doses_at(dose_history: pd.DataFrame, customer_ids, date) -> pd.DataFrame:
    """Open planned-dose rows of each customer on a day, for the date part of the hazard model (per customer, any disease).

    Uses the same definition as the candidate table (due_dates.open_planned_dose_rows and due_dates.newest_planned_dose_created_date):
    internal rows only, not yet given on ``date``, created on or before ``date``, the NEWEST open row; expected_date and
    package_planned_date are never read.
    Input: dose_history (part 2), customer_ids, and ``date``: one day for all customers (a required day), OR a list, array or
    Series of days with one day per element of customer_ids (the same customer may repeat with different days; an empty
    day, NaT, gives no open row).
    Output: with one day, one row per distinct customer_id; with one day per customer, one row per element of customer_ids,
    in the same order, plus the column ``date``. Columns: customer_id, has_open_planned_dose (bool, any disease),
    newest_open_planned_dose_age_days (Int64: days from the newest open row's creation day to the day; empty when there is none).
    Per disease the same values are in the candidate table (has_open_planned_dose, open_planned_dose_age_days); over the
    diseases of a customer this value is the smallest of them. A day on which nobody has an open row gives False and empty.
    Examples: open rows created 2021-01-05 and 2025-10-10, date 2025-10-31 -> True, 21;
    customer_ids [k1, k1], dates [2025-10-31, 2025-09-01] -> two rows, each with the age on its own day.
    """
    per_customer = isinstance(date, (list, tuple, np.ndarray, pd.Series, pd.Index))
    if per_customer:
        ids_list = list(customer_ids)
        days = pd.to_datetime(pd.Series(list(date))).dt.normalize().reset_index(drop=True)
        if len(days) != len(ids_list):
            raise ValueError(f"date has {len(days)} elements but customer_ids has {len(ids_list)}")
        asked = pd.DataFrame({"position": range(len(ids_list)), "customer_id": ids_list, "date": days})
    else:
        ids = pd.unique(pd.Series(list(customer_ids)))
        asked = pd.DataFrame({"position": range(len(ids)), "customer_id": ids, "date": pd.Timestamp(date).normalize()})
    d = dose_history[dose_history.customer_id.isin(set(asked.customer_id))
                     & dose_history.source.eq("internal")][["customer_id", "source", "completed_on", "schedule_created_at"]]
    m = asked.dropna(subset=["date"]).merge(d, on="customer_id")
    m = m.assign(step_date=m.date, real_data_cutoff_date=m.date)
    latest = due_dates.newest_planned_dose_created_date(due_dates.open_planned_dose_rows(m), ["position"])
    created = pd.to_datetime(asked.position.map(latest.to_dict()))
    out = pd.DataFrame({"customer_id": asked.customer_id.to_numpy()})
    out["has_open_planned_dose"] = created.notna().to_numpy()
    out["newest_open_planned_dose_age_days"] = (asked.date - created).dt.days.astype("Int64")
    if per_customer:
        out["date"] = asked.date.to_numpy()
    return out


def open_package_rows_at(dose_history: pd.DataFrame, customer: pd.DataFrame, regimen: pd.DataFrame,
                         anchors: pd.DataFrame, require_first_package_date: bool = True) -> pd.DataFrame:
    """Open package rows of each anchor on its real-data cut-off date (clause 3.6).

    The creation date of each contract line is not delivered, so a dose row of dose_history stands for an unused
    contract line. A row counts when ALL hold on the anchor's cut-off date: (a) payment_type = package, (b)
    schedule_created_at on or before the cut-off date, (c) the customer's first_package_date on or before the
    cut-off date (set require_first_package_date False only to count the rows condition (c) removes), (d) the
    dose is not given on the cut-off date (completed_on empty or later).
    Input: dose_history with payment_type and package_id (part 2), customer, regimen (disease_list), anchors with
    anchor_id, customer_id and real_data_cutoff_date. Output: anchor_id, dose_id, disease, schedule_created_at,
    package_id; one row per disease of the dose.
    Example: a package dose 2 row created 2025-10-01, not given, first_package_date 2025-10-01, cut-off 2025-10-31
    -> kept; the same row with first_package_date 2025-12-01 -> removed by (c).
    """
    cols = ["anchor_id", *due_dates.OPEN_PACKAGE_ROW_COLUMNS]
    d = dose_history[dose_history.payment_type.eq("package")]
    d = d[["dose_id", "customer_id", "regimen_id", "completed_on", "schedule_created_at", "package_id"]]
    a = anchors[["anchor_id", "customer_id", "real_data_cutoff_date"]]
    m = a.merge(d, on="customer_id")
    cutoff = pd.to_datetime(m.real_data_cutoff_date).dt.normalize()
    keep = pd.to_datetime(m.schedule_created_at).dt.normalize().le(cutoff)
    keep &= m.completed_on.isna() | (pd.to_datetime(m.completed_on).dt.normalize() > cutoff)
    if require_first_package_date:
        first_package = pd.to_datetime(m.customer_id.map(customer.drop_duplicates("customer_id").set_index("customer_id").first_package_date))
        keep &= first_package.le(cutoff).fillna(False)
    m = m[keep]
    names = regimen.drop_duplicates("regimen_id").set_index("regimen_id").disease_list
    m = m.assign(disease=m.regimen_id.map(lambda r: due_dates.split_diseases(names.get(r)))).explode("disease")
    m = m[m.disease.notna()]
    m["schedule_created_at"] = pd.to_datetime(m.schedule_created_at).dt.normalize()
    return m[cols].reset_index(drop=True)


def regimen_catalog(regimen: pd.DataFrame, dose_history: pd.DataFrame) -> pd.DataFrame:
    """The regimen table with its product and its launch date, computed once on the whole dose history.

    Adds product_id where the table has none: the vaccine_id most often used in the doses of that regimen
    (the regimen table delivers no product; 2026-12-09). Adds launch_date:
    the first day of the month of regimen_created_at, or of the first dose given
    at the provider when a dose exists earlier. The launch plan is treated as known in advance, so doses
    after the origin may set it.
    Input: regimen (part 2), dose_history (part 2). Output: the regimen table plus launch_date, with product_id filled.
    Example: regimen 579 created on 2026-06-05 with the first provider dose on 2025-09-12 -> launch_date 2025-09-01.
    """
    reg = regimen.copy()
    given = dose_history[dose_history.completed_on.notna() & dose_history.source.eq("internal")]
    first = given.groupby("regimen_id").completed_on.min()
    created = pd.to_datetime(reg.regimen_created_at) if "regimen_created_at" in reg else pd.Series(pd.NaT, index=reg.index)
    first_dose = reg.regimen_id.map(first)
    earliest = pd.concat([created, first_dose], axis=1).min(axis=1)
    if "regimen_first_use_date" in reg and reg.regimen_first_use_date.notna().any():
        # the first day of use over all customers (delivered 2026-12-12) replaces the launch month computed from the sample
        reg["launch_date"] = pd.to_datetime(reg.regimen_first_use_date).dt.normalize().fillna(earliest.dt.to_period("M").dt.to_timestamp())
    else:
        reg["launch_date"] = earliest.dt.to_period("M").dt.to_timestamp()
    mode = given.dropna(subset=["vaccine_id"]).groupby("regimen_id").vaccine_id.agg(lambda x: x.value_counts().index[0])
    if "product_id" not in reg:
        reg["product_id"] = pd.NA
    reg["product_id"] = reg.product_id.astype("Int64").fillna(reg.regimen_id.map(mode).astype("Int64"))
    return reg


def launch_plan(catalog: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """The launch plan: one row per regimen launched after the origin.

    Input: the output of regimen_catalog; origin, a required day. Output: regimen_id, product_id, disease_list,
    launch_date (first day of the launch month), is_new_disease (no regimen of any of its diseases was
    launched on or before the origin). Example: a flu regimen launched 2026-08-01 -> is_new_disease False;
    an enterovirus 71 regimen launched 2026-10-01 with no earlier regimen of that disease -> True.
    """
    origin = pd.Timestamp(origin).normalize()
    first = catalog.drop_duplicates("regimen_id")
    old = {d for dl in first.loc[first.launch_date <= origin, "disease_list"] for d in due_dates.split_diseases(dl)}
    new = first[first.launch_date > origin][["regimen_id", "product_id", "disease_list", "launch_date"]].copy()
    new["is_new_disease"] = [not any(d in old for d in due_dates.split_diseases(dl)) for dl in new.disease_list]
    return new.sort_values(["launch_date", "regimen_id"]).reset_index(drop=True)


def _disease_given_at_end(spell_table: pd.DataFrame, dose_history: pd.DataFrame) -> pd.DataFrame:
    """(spell_id, disease) pairs given at the provider on the day a spell ends with a visit (event 1)."""
    s = spell_table[spell_table.event.eq(1)][["spell_id", "customer_id", "end_date"]]
    d = dose_history[dose_history.source.eq("internal") & dose_history.completed_on.notna()]
    d = d.assign(end_date=d.completed_on.dt.normalize())[["customer_id", "end_date", "disease_list"]]
    g = s.merge(d, on=["customer_id", "end_date"])
    g = g.assign(disease=g.disease_list.map(due_dates.split_diseases)).explode("disease").dropna(subset=["disease"])
    return g[["spell_id", "customer_id", "disease"]].drop_duplicates()


def spell_candidates(spell_table: pd.DataFrame, dose_history: pd.DataFrame, regimen: pd.DataFrame,
                     customer: pd.DataFrame, origin: pd.Timestamp, c_horizon_days: int = due_dates.C_HORIZON_DAYS) -> pd.DataFrame:
    """One candidate per waiting spell and disease (clause 3.4).

    Training rows: candidates known at the end of the spell's start day (planned-dose rows created by then). Test rows:
    candidates known at the origin (planned-dose rows created by the origin; doses given elsewhere and entered by then count).
    days_until_due_date counts from the spell start. is_given_at_next_visit (training rows only) = 1 when a
    dose of that disease was given at the provider on the spell's end date and the spell ended with a visit,
    whatever the regimen or product. Pass the regimen table of regimen_catalog so that launch dates and
    products are there.
    Example: spell from 2025-09-01 to 2025-10-03 (event 1), candidate "K1#Flu", and a flu dose given on
    2025-10-03 -> is_given_at_next_visit 1.
    """
    origin = pd.Timestamp(origin).normalize()
    s = spell_table
    is_test = s.split.eq("test")
    anchors = pd.DataFrame({
        "anchor_id": s.spell_id, "customer_id": s.customer_id,
        "step_date": np.where(is_test, origin, s.start_date).astype("datetime64[ns]"),
        "real_data_cutoff_date": np.where(is_test, origin, s.start_date).astype("datetime64[ns]"),
        "spell_start_date": s.start_date})
    c = due_dates.candidates_at(dose_history, regimen, customer, anchors, c_horizon_days=c_horizon_days).rename(
        columns={"anchor_id": "spell_id"})
    given = _disease_given_at_end(s[s.split.eq("train")], dose_history).assign(_hit=1)
    c = c.merge(given[["spell_id", "disease", "_hit"]], on=["spell_id", "disease"], how="left")
    train = c.spell_id.isin(s.loc[s.split.eq("train"), "spell_id"])
    c["is_given_at_next_visit"] = pd.array(np.where(train, c._hit.fillna(0), np.nan), dtype="Int8")
    return c[list(PART3_COLUMNS["candidates"])].reset_index(drop=True)


def missed_doses(spell_table: pd.DataFrame, candidate_table: pd.DataFrame, dose_history: pd.DataFrame,
                 regimen: pd.DataFrame, customer: pd.DataFrame,
                 c_horizon_days: int = due_dates.C_HORIZON_DAYS) -> pd.DataFrame:
    """(spell, disease) pairs given at the provider at the visit that ends a spell but missing from its candidates.

    Every disease with a regimen launched by the date of the spell is a candidate, so a pair can only be missing for
    two reasons (c_horizon_days is not used any more):
    - no_regimen_for_disease: no regimen row covers the disease;
    - regimen_launched_after_start: every regimen of the disease is launched after the start of the spell;
    - other: anything else (a bug if it is not empty).
    One row per missed pair: spell_id, customer_id, split, disease, had_disease (the customer had a dose of the
    disease known at the start), age_group (16 age bins at the spell start), reason.
    Example: a dose of enterovirus 71 given when its only regimen launches after the start of the spell ->
    regimen_launched_after_start.
    """
    s = spell_table[spell_table.event.eq(1)]
    pairs = _disease_given_at_end(s, dose_history)
    have = candidate_table[["spell_id", "disease"]].drop_duplicates().assign(_hit=1)
    m = pairs.merge(have, on=["spell_id", "disease"], how="left")
    m = m[m._hit.isna()].drop(columns="_hit").merge(s[["spell_id", "split", "start_date"]], on="spell_id")
    m = m.reset_index(drop=True)
    birth = m.customer_id.map(customer.drop_duplicates("customer_id").set_index("customer_id").birth_date)
    reg = regimen.drop_duplicates(["regimen_id", "dose_no"])
    first = reg[reg.dose_no == 1].assign(disease=lambda x: x.disease_list.map(due_dates.split_diseases)).explode("disease")
    avail_col = "launch_date" if "launch_date" in reg else "regimen_created_at" if "regimen_created_at" in reg else None
    first = first.dropna(subset=["disease"])
    launch = (first.groupby("disease")[avail_col].min() if avail_col else pd.Series(pd.NaT, index=first.disease.unique()))
    kd = dose_history[dose_history.completed_on.notna()][["customer_id", "regimen_id", "completed_on"]]
    x = m[["spell_id", "customer_id", "start_date"]].drop_duplicates().merge(kd, on="customer_id")
    x = x[x.completed_on.dt.normalize() <= x.start_date]
    x = x.merge(reg.drop_duplicates("regimen_id")[["regimen_id", "disease_list"]], on="regimen_id")
    x = x.assign(disease=x.disease_list.map(due_dates.split_diseases)).explode("disease")
    had = set(zip(x.spell_id, x.disease))
    reasons = []
    for row in m.itertuples(index=False):
        if row.disease not in launch.index:
            reasons.append("no_regimen_for_disease")
        elif pd.notna(launch[row.disease]) and pd.Timestamp(launch[row.disease]) > row.start_date:
            reasons.append("regimen_launched_after_start")
        else:
            reasons.append("other")
    m["had_disease"] = [(r.spell_id, r.disease) in had for r in m.itertuples(index=False)]
    m["age_group"] = groups.age_bin(birth, m.start_date).to_numpy() if len(m) else []
    m["reason"] = reasons
    return m[["spell_id", "customer_id", "split", "disease", "had_disease", "age_group", "reason"]]


def missed_summary(missed: pd.DataFrame, n_given: int) -> pd.DataFrame:
    """Counts of missed (spell, disease) pairs by split, reason and age group, with the share of all pairs given at
    the visits that end spells (n_given). Example row: train, max_age_not_after_min_age, 2-4y, 294, 0.025."""
    out = missed.groupby(["split", "reason", "age_group"], dropna=False).size().rename("pairs").reset_index()
    out["share_of_given"] = out.pairs / max(n_given, 1)
    return out.sort_values(["split", "pairs"], ascending=[True, False]).reset_index(drop=True)


def given_at_train_ends(spell_table: pd.DataFrame, dose_history: pd.DataFrame) -> int:
    """Number of (spell, disease) pairs given at the provider at the visits that end spells (the denominator of
    missed_summary): training and test spells that end with a visit."""
    return int(len(_disease_given_at_end(spell_table, dose_history)))


def candidate_coverage(spell_table: pd.DataFrame, candidate_table: pd.DataFrame, dose_history: pd.DataFrame) -> pd.DataFrame:
    """Coverage of true diseases and the number of candidates per spell, by split.

    Coverage = (spell, disease) pairs given at the visit that ends the spell and found among the candidates /
    all such pairs. Also the candidates per spell by kind (series_in_progress, new_disease, comeback), the
    share with an open planned-dose row, and the share of candidates given at the next visit (training rows).
    Input: spells, candidates (part 3), dose_history. Output: one row per split and measure.
    Example: 100 pairs given, 95 among the candidates -> coverage 0.95; 20 candidates per spell of which
    2.6 are given -> share_given 0.13.
    """
    rows = []
    for split, s in spell_table.groupby("split"):
        pairs = _disease_given_at_end(s, dose_history)
        c = candidate_table[candidate_table.spell_id.isin(s.spell_id)]
        hit = pairs.merge(c[["spell_id", "disease"]].drop_duplicates(), on=["spell_id", "disease"])
        n = max(len(s), 1)
        rows += [(split, "spells", float(len(s))), (split, "true_pairs", float(len(pairs))),
                 (split, "pairs_in_candidates", float(len(hit))),
                 (split, "coverage", len(hit) / max(len(pairs), 1)),
                 (split, "candidates_per_spell", len(c) / n)]
        for kind, k in c.groupby("candidate_kind"):
            rows.append((split, f"candidates_per_spell_{kind}", len(k) / n))
        rows.append((split, "open_planned_dose_per_spell", float(c.has_open_planned_dose.sum()) / n))
        if split == "train":
            rows.append((split, "share_given_at_next_visit", float(c.is_given_at_next_visit.astype("float").mean())))
    return pd.DataFrame(rows, columns=["split", "measure", "value"])


def _state_candidate_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = [*due_dates.CANDIDATE_COLUMNS, *due_dates.STATE_CANDIDATE_EXTRA]
    return df[cols].reset_index(drop=True)


def doses_at(tables: dict[str, pd.DataFrame], anchors: pd.DataFrame, origin: pd.Timestamp,
             data_end: pd.Timestamp, chunk: int = 200_000) -> pd.DataFrame:
    """Doses known given at the end of each anchor's step_date day, with their due dates (pure, vectorized).

    Input: the part 2 tables (dose_history, regimen); anchors with customer_id and step_date, and optionally
    anchor_id (default: the row number as text); origin and data_end (required; every step_date must be on or
    before the origin, and doses after data_end are ignored).
    A provider dose counts once completed_on <= step_date; a dose given elsewhere only once its
    schedule_created_at <= step_date (end of day). due_date = completed_on of the previous known dose of the
    same course + interval_days of that previous dose (regimen table); empty for dose 1, when no previous
    dose is known, or when the interval is unknown. expected_date is never read.
    Output: anchor_id, customer_id, step_date and STATE_DOSE_COLUMNS, one row per anchor and known dose.
    Example: anchor (K01, 2025-09-01) with dose 1 on 2025-08-01 (interval 30) and dose 2 on 2025-09-01 ->
    two rows; dose 2 has due_date 2025-08-31. Used by states_at (CustomerState.doses) and by the hazard model for the
    features "past product switches" and "average past delay".
    """
    origin = pd.Timestamp(origin).normalize()
    a = anchors.copy()
    a["step_date"] = pd.to_datetime(a.step_date).dt.normalize()
    if (a.step_date > origin).any():
        raise ValueError("every step_date must be on or before the origin")
    if "anchor_id" not in a:
        a["anchor_id"] = np.arange(len(a)).astype(str)
    a = a[["anchor_id", "customer_id", "step_date"]]
    reg = tables["regimen"]
    iv = reg.drop_duplicates(["regimen_id", "dose_no"]).set_index(["regimen_id", "dose_no"]).interval_days
    dh = tables["dose_history"]
    dh = dh.loc[dh.customer_id.isin(set(a.customer_id)) & dh.completed_on.notna()
                & (dh.completed_on <= pd.Timestamp(data_end)),
                ["customer_id", "patient_regimen_id", "regimen_id", "dose_no", "vaccine_id", "source", "completed_on",
                 "schedule_created_at"]]
    cols = ["anchor_id", "customer_id", "step_date", *due_dates.STATE_DOSE_COLUMNS]
    parts = []
    for i in range(0, max(len(a), 1), chunk):
        da = a.iloc[i:i + chunk].merge(dh, on="customer_id")
        da = da[due_dates._known_given_at(da)].sort_values(["anchor_id", "patient_regimen_id", "dose_no",
                                                            "completed_on"])
        prev = da.groupby(["anchor_id", "patient_regimen_id"])[["completed_on", "dose_no"]].shift(1)
        prev_iv = pd.Series(pd.MultiIndex.from_arrays([da.regimen_id, prev.dose_no]).map(iv), index=da.index)
        da["due_date"] = prev.completed_on + pd.to_timedelta(prev_iv.astype("Float64").astype(float), unit="D")
        parts.append(da[cols])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def states_at(tables: dict[str, pd.DataFrame], anchors: pd.DataFrame, origin: pd.Timestamp,
              data_end: pd.Timestamp, c_horizon_days: int = due_dates.C_HORIZON_DAYS) -> list[due_dates.CustomerState]:
    """One CustomerState per anchor (a customer at a date on or before the origin).

    Input: the part 2 tables (customer, dose_history, regimen); anchors with customer_id and step_date (end of
    that day), and optionally real_data_cutoff_date (default step_date); origin and data_end (explicit, clause 1.2).
    Every step_date must be on or before the origin. Only facts known at step_date are used: provider visits on or
    before step_date, external visits entered by step_date, doses known given by step_date (due_dates.known_given),
    schedule rows created by real_data_cutoff_date (the real-data cut-off date), real purchases and open package
    rows by the same date (clause 3.6). Anchors with no provider visit by step_date are skipped.
    The Transformer uses it for scheduled sampling (the state at the start of each training spell, then replayed with
    update_candidates); build_states uses it at the origin.
    Example: anchor (K01, 2025-09-01) where K01 visited on 2025-09-01 -> last_provider_visit 2025-09-01,
    days_waited 0.
    """
    origin = pd.Timestamp(origin).normalize()
    a = anchors.copy()
    a["step_date"] = pd.to_datetime(a.step_date).dt.normalize()
    if (a.step_date > origin).any():
        raise ValueError("every step_date must be on or before the origin")
    a["real_data_cutoff_date"] = pd.to_datetime(a.get("real_data_cutoff_date", a.step_date)).dt.normalize()
    cust, dh, reg = tables["customer"], tables["dose_history"], tables["regimen"]
    if "launch_date" not in reg:  # the product and the launch date come from the WHOLE dose history (clause 3.4):
        # only valid when tables["dose_history"] is the whole history; a caller with a part of it passes the catalogued regimen
        reg = regimen_catalog(reg, dh)
        tables = {**tables, "regimen": reg}
    due_dates.require_regimen_product(reg)
    keep = set(a.customer_id)
    cust, dh = cust[cust.customer_id.isin(keep)], dh[dh.customer_id.isin(keep)]
    v = visits(dh, origin, data_end)
    v["_known_from"] = pd.to_datetime(v.entered_in_system_date).dt.normalize()
    a = a.reset_index(drop=True).assign(anchor_id=lambda x: x.index.astype(str))
    pv = v[v.source.eq("provider")][["customer_id", "visit_date"]]
    last = a[["anchor_id", "customer_id", "step_date"]].merge(pv, on="customer_id")
    last = last[last.visit_date <= last.step_date].groupby("anchor_id").visit_date.max()
    a["last_provider_visit"] = a.anchor_id.map(last)
    a = a[a.last_provider_visit.notna()]
    cand = due_dates.candidates_at(dh, reg, cust, a.assign(spell_start_date=a.last_provider_visit),
                                   c_horizon_days=c_horizon_days)
    cand_by = {k: _state_candidate_frame(g) for k, g in cand.groupby("anchor_id", sort=False)}
    # visits known at each step_date, renumbered within the anchor
    va = a[["anchor_id", "customer_id", "step_date"]].merge(v, on="customer_id")
    va = va[(va._known_from <= va.step_date) & (va.visit_date <= va.step_date)].sort_values(["anchor_id", "visit_date"])
    va["visit_index"] = va.groupby("anchor_id").cumcount() + 1
    va["days_since_previous_visit"] = va.groupby("anchor_id").visit_date.diff().dt.days.astype("Int64")
    vcols = list(due_dates.VISIT_COLUMNS)
    v_by = {k: g[vcols].reset_index(drop=True) for k, g in va.groupby("anchor_id", sort=False)}
    # regimens started by each step_date (doses known given), and the diseases they cover
    dcols = list(due_dates.STATE_DOSE_COLUMNS)
    da = doses_at(tables, a[["anchor_id", "customer_id", "step_date"]], origin, data_end)
    started = da.groupby("anchor_id").regimen_id.agg(lambda x: frozenset(int(r) for r in x))
    dose_by = {k: g[dcols].reset_index(drop=True) for k, g in da.groupby("anchor_id", sort=False)}
    empty_d = pd.DataFrame(columns=dcols)
    reg_dis = reg.drop_duplicates("regimen_id").set_index("regimen_id").disease_list
    c = cust.drop_duplicates("customer_id").set_index("customer_id")
    static_cols = [x for x in ("sex", "province_name", "strata_id", "sample_weight", "first_visit_date") if x in c]
    static_by = c[static_cols].to_dict("index")
    # purchases: real dates count only on or before the real-data cut-off date (clause 3.6)
    cutoff = a.real_data_cutoff_date.reset_index(drop=True)
    def known_purchase(column):
        if column not in c:
            return pd.Series(pd.NaT, index=range(len(a)), dtype="datetime64[ns]")
        date = pd.to_datetime(a.customer_id.map(c[column]).reset_index(drop=True))
        return date.where(date.le(cutoff))
    first_package_known, first_single_known = known_purchase("first_package_date"), known_purchase("first_single_date")
    if "payment_type" in dh:
        package_rows = open_package_rows_at(dh, cust, reg, a)
    else:
        package_rows = pd.DataFrame(columns=["anchor_id", *due_dates.OPEN_PACKAGE_ROW_COLUMNS])
    package_by = {k: g[list(due_dates.OPEN_PACKAGE_ROW_COLUMNS)].reset_index(drop=True)
                  for k, g in package_rows.groupby("anchor_id", sort=False)}
    empty_package = pd.DataFrame(columns=list(due_dates.OPEN_PACKAGE_ROW_COLUMNS))
    if "first_package_date" in c:
        ctype = groups.customer_type_at(first_package_known.reset_index(drop=True),
                                        first_single_known.reset_index(drop=True),
                                        a.step_date.reset_index(drop=True)).to_numpy()
    else:
        ctype = np.full(len(a), pd.NA)
    birth = c.birth_date
    empty_v = pd.DataFrame(columns=vcols)
    empty_c = _state_candidate_frame(cand.iloc[0:0])
    states = []
    for i, row in enumerate(a.itertuples(index=False)):
        k, step_date = row.customer_id, row.step_date
        st = started.get(row.anchor_id, frozenset())
        covered = frozenset(d for r in st for d in due_dates.split_diseases(reg_dis.get(r)))
        states.append(due_dates.CustomerState(
            customer_id=k, step_date=step_date, birth_date=birth[k],
            static={**static_by.get(k, {}), "customer_type_at_step_date": ctype[i]},
            visits=v_by.get(row.anchor_id, empty_v), last_provider_visit=row.last_provider_visit,
            days_waited=int((step_date - row.last_provider_visit).days),
            candidates=cand_by.get(row.anchor_id, empty_c), started_regimen_ids=st, covered_diseases=covered,
            doses=dose_by.get(row.anchor_id, empty_d), real_data_cutoff_date=row.real_data_cutoff_date,
            first_package_date=first_package_known.iloc[i], first_single_date=first_single_known.iloc[i],
            open_package_rows=package_by.get(row.anchor_id, empty_package)))
    return states


def build_states(tables: dict[str, pd.DataFrame], origin: pd.Timestamp, train_start: pd.Timestamp,
                 data_end: pd.Timestamp, customer_ids=None, c_horizon_days: int = due_dates.C_HORIZON_DAYS) -> list[due_dates.CustomerState]:
    """One CustomerState per customer with a waiting spell open at the end of the origin day (the test rows
    of spells): states_at with step_date = real_data_cutoff_date = origin. Input: the part 2 tables, origin,
    train_start and data_end (explicit, clause 1.2), optionally a list of customer_ids.
    Example: last provider visit 2025-09-01 -> state with step_date 2025-10-31, days_waited 60.
    """
    origin = pd.Timestamp(origin).normalize()
    cust, dh = tables["customer"], tables["dose_history"]
    if customer_ids is not None:
        keep = set(customer_ids)
        cust, dh = cust[cust.customer_id.isin(keep)], dh[dh.customer_id.isin(keep)]
    sp = spells(visits(dh, origin, data_end), cust, origin, train_start, data_end)
    te = sp[sp.split.eq("test")]
    anchors = pd.DataFrame({"customer_id": te.customer_id, "step_date": origin})
    return states_at(tables, anchors, origin, data_end, c_horizon_days=c_horizon_days)


def build_all(tables: dict[str, pd.DataFrame], origin: pd.Timestamp, train_start: pd.Timestamp,
              data_end: pd.Timestamp, c_horizon_days: int = due_dates.C_HORIZON_DAYS) -> dict[str, pd.DataFrame]:
    """All four part 3 tables from the part 2 tables. Output: {"vaccine_disease", "visits", "spells",
    "candidates"} -> DataFrame with the PART3_COLUMNS columns."""
    dh = tables["dose_history"]
    v = visits(dh, origin, data_end)
    sp = spells(v, tables["customer"], origin, train_start, data_end)
    reg = tables["regimen"] if "launch_date" in tables["regimen"] else regimen_catalog(tables["regimen"], dh)
    return {"vaccine_disease": vaccine_disease(dh, data_end), "visits": v, "spells": sp,
            "candidates": spell_candidates(sp, dh, reg, tables["customer"], origin, c_horizon_days)}
