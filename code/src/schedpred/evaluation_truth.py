"""The truth the predictions are compared with (module: evaluation).

From the shared inputs of the data contract (part 3: visits, test spells, candidates) and the
customer table, this file builds one row per customer of the test spells: the days to the next three
provider visits after the forecast origin, the diseases given at each, the days already waited at the
origin and the group labels (age group, customer type, length of history). The origin and the last
observed day are required arguments; only facts up to the last observed day are used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from schedpred import due_dates, groups

TRUTH_COLUMNS = (
    "customer_id", "sample_weight", "strata_id", "days_waited_at_origin", "age_bin", "customer_type", "history_group",
    "time_day", "event",  # days from the origin to the first visit, or to the last observed day; 1 = visit seen
    "visit_day_1", "visit_day_2", "visit_day_3",  # days from the origin, NaN when no such visit
    "diseases_1", "diseases_2", "diseases_3",  # diseases given at that visit, None when no such visit
    "is_visit_beyond_730_days",  # 1 when the true first visit comes more than 730 days after the previous visit (the models give hazards to day 730 only)
    "overdue_at_origin",  # 1 when an open planned-dose row or the next dose of a regimen in progress is past its due date at the origin
)
HISTORY_GROUPS = ("1 visit", "2-4 visits", "5+ visits")


def history_group(n_visits: pd.Series) -> pd.Series:
    """Label from the number of provider visits up to the origin: 1, 2 to 4, 5 or more (research question 2).

    Example: 1 visit -> "1 visit"; 3 visits -> "2-4 visits"; 7 visits -> "5+ visits".
    """
    n = pd.Series(n_visits)
    return pd.Series(np.select([n <= 1, n <= 4], list(HISTORY_GROUPS[:2]), default=HISTORY_GROUPS[2]), index=n.index)


def build_truth(spells: pd.DataFrame, visits: pd.DataFrame, customer: pd.DataFrame, candidates: pd.DataFrame,
                origin: pd.Timestamp, data_end: pd.Timestamp) -> pd.DataFrame:
    """One truth row per customer that has a test spell (open at the origin).

    Input: spells, visits, candidates (clauses 3.2 to 3.4), customer table, origin and data_end (explicit).
    Only provider visits after the origin and up to data_end count as next visits. The true first visit
    comes from the visits table, not from the spell event, so customers whose spell is longer than 730 days
    are not hidden. overdue_at_origin: a test candidate with a due date on or before the origin.
    Output: DataFrame with the columns of ``TRUTH_COLUMNS``.
    Example: last visit 2025-09-01, next provider visit 2025-12-10: visit_day_1 = 40, days_waited_at_origin = 60.
    """
    origin, data_end = pd.Timestamp(origin).normalize(), pd.Timestamp(data_end).normalize()
    te = spells[spells.split.eq("test")].drop_duplicates("customer_id")
    pv = visits[visits.source.eq("provider")]
    seen_before = pv[pv.visit_date <= origin].groupby("customer_id").size()
    after = pv[(pv.visit_date > origin) & (pv.visit_date <= data_end)].sort_values(["customer_id", "visit_date"])
    after = after.assign(step=after.groupby("customer_id").cumcount() + 1)
    after = after[after.step <= 3]
    after = after.assign(day=(after.visit_date - origin).dt.days)
    days = after.pivot(index="customer_id", columns="step", values="day")
    dis = after.pivot(index="customer_id", columns="step", values="diseases")

    cust = customer.drop_duplicates("customer_id").set_index("customer_id")
    out = te[["customer_id", "sample_weight", "days_waited_at_origin"]].copy()
    out["strata_id"] = out.customer_id.map(cust.strata_id)
    birth = pd.to_datetime(out.customer_id.map(cust.birth_date))
    out["age_bin"] = groups.age_bin(birth, origin).to_numpy()
    out["customer_type"] = groups.customer_type_at(
        out.customer_id.map(cust.first_package_date), out.customer_id.map(cust.first_single_date), origin).to_numpy()
    out["history_group"] = history_group(out.customer_id.map(seen_before).fillna(0).astype(int)).to_numpy()
    for k in (1, 2, 3):
        out[f"visit_day_{k}"] = out.customer_id.map(days[k] if k in days else pd.Series(dtype=float)).astype(float)
        out[f"diseases_{k}"] = out.customer_id.map(dis[k] if k in dis else pd.Series(dtype=object))
        out[f"diseases_{k}"] = out[f"diseases_{k}"].map(lambda x: tuple(x) if isinstance(x, (list, tuple, np.ndarray)) else None)
    out["event"] = out.visit_day_1.notna().astype(int)
    out["time_day"] = out.visit_day_1.fillna((data_end - origin).days)
    out["is_visit_beyond_730_days"] = (out.visit_day_1.notna() & ((out.visit_day_1 + out.days_waited_at_origin.astype(float)) > 730)).astype(int)
    out["overdue_at_origin"] = out.customer_id.isin(overdue_customers(candidates, spells, origin)[0]).astype(int)
    out["days_waited_at_origin"] = out.days_waited_at_origin.astype(int)
    return out[list(TRUTH_COLUMNS)].reset_index(drop=True)


def overdue_customers(candidates: pd.DataFrame, spells: pd.DataFrame, origin: pd.Timestamp) -> tuple[set, int]:
    """Customers of the test spells with a dose past its due date at the origin, for the reminder ranking.

    A customer is overdue only when a candidate that has an open planned-dose row (has_open_planned_dose = 1) or is the next dose of a series in
    progress has a due date on or before the origin; a new-disease or comeback candidate is never overdue. Input: candidates and spells (clauses 3.3, 3.4), origin. Output: (set of customer ids, number of customers left
    out only because every such candidate has an empty due date, counted and never filled).
    Example: dose 2 of a regimen in progress due 2025-09-15 at origin 2025-10-31: overdue by 46 days.
    """
    origin = pd.Timestamp(origin).normalize()
    te = spells[spells.split.eq("test")][["spell_id", "customer_id"]]
    c = candidates.merge(te, on="spell_id")
    c = c[c.candidate_kind.eq("series_in_progress") | (c.has_open_planned_dose.fillna(0) == 1)]
    dated = c[c.due_date.notna()]
    overdue = set(dated[pd.to_datetime(dated.due_date) <= origin].customer_id)
    only_empty = set(c.customer_id) - set(dated.customer_id)
    return overdue, len(only_empty)


def given_candidates_step1(dose_history: pd.DataFrame, candidates: pd.DataFrame, spells: pd.DataFrame,
                           truth: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Candidate doses actually given at the first visit after the origin (truth for the dose set at step 1).

    A candidate counts when a provider dose of its disease was completed on the day of the customer's first
    visit after the origin, whatever the regimen or product (candidates are per disease). Output: DataFrame
    customer_id, candidate_id, disease. Example: candidate "K1#Flu" and a flu dose given on the visit day.
    """
    origin = pd.Timestamp(origin).normalize()
    te = spells[spells.split.eq("test")][["spell_id", "customer_id"]]
    cand = candidates.merge(te, on="spell_id")[["customer_id", "candidate_id", "disease"]]
    first = truth.loc[truth.visit_day_1.notna(), ["customer_id", "visit_day_1"]]
    first = first.assign(visit_date=origin + pd.to_timedelta(first.visit_day_1, unit="D"))
    d = dose_history[dose_history.source.eq("internal") & dose_history.completed_on.notna()]
    d = d.assign(visit_date=pd.to_datetime(d.completed_on).dt.normalize())[["customer_id", "disease_list", "visit_date"]]
    given = first.merge(d, on=["customer_id", "visit_date"])
    given = given.assign(disease=given.disease_list.map(due_dates.split_diseases)).explode("disease").dropna(
        subset=["disease"]).drop_duplicates(["customer_id", "disease"])
    out = cand.merge(given[["customer_id", "disease"]], on=["customer_id", "disease"])
    return out[["customer_id", "candidate_id", "disease"]].reset_index(drop=True)


def true_doses_step1(dose_history: pd.DataFrame, truth: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Provider doses given at the first visit after the origin, one row per (customer, regimen, dose number).

    Includes doses that are not in the candidate list (for example first doses of a regimen), so the share of true
    doses that no candidate covers is visible. Output: DataFrame customer_id, regimen_id, dose_no.
    Example: a visit with 3 doses, one of which is not a candidate: 3 rows here, 2 in ``given_candidates_step1``.
    """
    origin = pd.Timestamp(origin).normalize()
    first = truth.loc[truth.visit_day_1.notna(), ["customer_id", "visit_day_1"]]
    first = first.assign(visit_date=origin + pd.to_timedelta(first.visit_day_1, unit="D"))
    d = dose_history[dose_history.source.eq("internal") & dose_history.completed_on.notna()]
    d = d.assign(visit_date=pd.to_datetime(d.completed_on).dt.normalize())[["customer_id", "regimen_id", "dose_no", "visit_date"]]
    return first.merge(d, on=["customer_id", "visit_date"]).drop_duplicates(["customer_id", "regimen_id", "dose_no"])[
        ["customer_id", "regimen_id", "dose_no"]].reset_index(drop=True)


def missed_doses_train(spells: pd.DataFrame, candidates: pd.DataFrame, dose_history: pd.DataFrame) -> dict:
    """Share of the diseases given at the visit that ends a training spell that are not among that spell's candidates.

    Counted on training spells that ended with a visit (event 1), over the (spell, disease) pairs of the provider doses
    given on the end date; a disease is covered when the candidate table has a candidate for it in that spell.
    Output: dict n_true_doses (pairs), n_candidates (pairs covered), share_missed. Example: 10 diseases given, 8 listed
    as candidates: share_missed 0.2.
    """
    ends = spells[spells.split.eq("train") & spells.event.eq(1)][["spell_id", "customer_id", "end_date"]]
    ends = ends.assign(end_date=pd.to_datetime(ends.end_date).dt.normalize())
    d = dose_history[dose_history.source.eq("internal") & dose_history.completed_on.notna()]
    d = d.assign(end_date=pd.to_datetime(d.completed_on).dt.normalize())[["customer_id", "disease_list", "end_date"]]
    true = ends.merge(d, on=["customer_id", "end_date"])
    true = true.assign(disease=true.disease_list.map(due_dates.split_diseases)).explode("disease").dropna(
        subset=["disease"]).drop_duplicates(["spell_id", "disease"])
    hit = true.merge(candidates[["spell_id", "disease"]].drop_duplicates(), on=["spell_id", "disease"])
    n_true, n_hit = len(true), len(hit)
    return {"n_true_doses": n_true, "n_candidates": n_hit, "share_missed": 1.0 - n_hit / n_true if n_true else float("nan")}


def candidate_category_labels(candidates: pd.DataFrame, spells: pd.DataFrame, disease_category: dict) -> pd.Series:
    """Vaccine category of each test customer, set from the candidate doses at the origin (not from the true visit).

    The category is the one of the first disease (in name order) of the candidate dose with the earliest due date of the
    customer's test spell; a dose with no due date comes last. Customers without a candidate, or whose disease is not in
    ``disease_category``, get no label (NaN). Input: candidates and spells (clauses 3.3, 3.4), {disease: category}.
    Output: Series indexed by customer_id. Example: earliest dose = measles, vaccine category of measles "infant series".
    """
    te = spells[spells.split.eq("test")][["spell_id", "customer_id"]]
    c = candidates.merge(te, on="spell_id")
    c = c.assign(due=pd.to_datetime(c.due_date)).sort_values(["customer_id", "due", "candidate_id", "disease"], na_position="last")
    first = c.drop_duplicates("customer_id").set_index("customer_id")
    return first.disease.map(disease_category)


# --- the six vaccine groups -----------------------------------
SEASONAL_DISEASES = ("Cúm", "Covid-19")
OTHER_DISEASES = ("Dại", "Thương hàn", "Tả", "Vắc xin sốt xuất huyết tứ giá", "Phòng bệnh do nhiễm enterovirus 71", "Sốt vàng",
                  "Huyết thanh kháng uốn ván", "Phòng các bệnh đường hô hấp dưới do RSV")
VACCINE_GROUPS = ("infant series", "pre-school booster", "adolescent", "adult", "seasonal", "other (travel and high-risk)")


def vaccine_group(disease: str, age_days) -> str:
    """The vaccine group of a disease for a customer at the due date (the six-group rule of 2026-12-09).

    (1) flu and COVID-19 are always "seasonal"; (2) rabies, typhoid, cholera, dengue, enterovirus 71, yellow fever, tetanus antiserum
    and RSV are always "other (travel and high-risk)"; (3) every other disease follows the customer's age at the due date: under
    2 years "infant series", 2 to 7 years "pre-school booster", 8 to 17 years "adolescent", 18 years and over "adult". One set of
    age limits for every disease. A missing age gives no label (None).
    Example: hepatitis B at 60 days -> "infant series"; at 7 years 200 days (2,750 days) -> "pre-school booster"; flu at any age -> "seasonal".
    """
    if disease in SEASONAL_DISEASES:
        return "seasonal"
    if disease in OTHER_DISEASES:
        return "other (travel and high-risk)"
    if age_days is None or pd.isna(age_days):
        return None
    years = float(age_days) / 365.25
    return "infant series" if years < 2 else "pre-school booster" if years < 8 else "adolescent" if years < 18 else "adult"


def candidate_vaccine_groups(candidates: pd.DataFrame, spells: pd.DataFrame, customer: pd.DataFrame, origin: pd.Timestamp) -> pd.Series:
    """The vaccine group of every candidate of the test spells, by the age at its due date.

    The age is the customer's age on the due date of the candidate; a candidate with no due date uses the origin (the prediction date).
    Input: candidates and spells (clauses 3.3, 3.4), the customer table (birth_date), the origin (explicit).
    Output: Series of the group names indexed by (customer_id, disease). Example: a hepatitis B candidate due when the baby is 60 days
    old is "infant series"; the same disease due at age 25 years is "adult".
    """
    te = spells[spells.split.eq("test")][["spell_id", "customer_id"]]
    c = candidates[["spell_id", "disease", "due_date"]].merge(te, on="spell_id")
    birth = pd.to_datetime(c.customer_id.map(customer.drop_duplicates("customer_id").set_index("customer_id").birth_date))
    when = pd.to_datetime(c.due_date).fillna(pd.Timestamp(origin))
    age = (when - birth).dt.days
    labels = [vaccine_group(d, a) for d, a in zip(c.disease, age)]
    return pd.Series(labels, index=pd.MultiIndex.from_arrays([c.customer_id, c.disease], names=["customer_id", "disease"]))


def true_dose_sets_step1(dose_history: pd.DataFrame, truth: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Provider doses given at the first visit after the origin, each as the set of diseases it covers (the truth for the dose-level F1).

    One row per (customer, regimen, dose number); a 6-in-1 dose is one row with six diseases. Output: customer_id, regimen_id, dose_no,
    diseases (a sorted tuple). Example: a visit with Infanrix hexa dose 2 and Rotarix dose 1 gives two rows, one with six diseases
    and one with rotavirus.
    """
    origin = pd.Timestamp(origin).normalize()
    first = truth.loc[truth.visit_day_1.notna(), ["customer_id", "visit_day_1"]]
    first = first.assign(visit_date=origin + pd.to_timedelta(first.visit_day_1, unit="D"))
    d = dose_history[dose_history.source.eq("internal") & dose_history.completed_on.notna()]
    d = d.assign(visit_date=pd.to_datetime(d.completed_on).dt.normalize())[["customer_id", "regimen_id", "dose_no", "disease_list", "visit_date"]]
    out = first.merge(d, on=["customer_id", "visit_date"]).drop_duplicates(["customer_id", "regimen_id", "dose_no"])
    out = out.assign(diseases=out.disease_list.map(lambda x: tuple(sorted(due_dates.split_diseases(x)))))
    return out[["customer_id", "regimen_id", "dose_no", "diseases"]].reset_index(drop=True)
