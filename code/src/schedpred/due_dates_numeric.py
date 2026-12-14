"""Numeric copy of update_candidates for the cluster (clause 3.5 of the data contract), used by the
scheduled sampling of the Transformer on the cluster.

This file needs only numpy. It holds no customer id, price or center name: dates are whole day numbers counted from one
reference day that the caller chooses (normally the forecast origin), diseases are column numbers, regimens are row numbers
of the regimen tables, and the courses of doses (patient_regimen_id) are integers. The functions that build the tables and
the state from the pandas objects live in due_dates.py (numeric_regimen_tables, numeric_state_of).

It copies, with the same results as the table version (tests/test_due_dates_numeric.py):
- every disease with a regimen launched by the step date is a candidate (the launch plan);
- the feature columns: is_completed_regimen, n_doses_received, days_since_last_dose, is_within_launched_age_range,
  is_older_than_every_max_age, has_waiting_time_regimen, waiting_time_end_date;
- every day count is counted up to the step date (the visit date), days_until_due_date from the start of the waiting period;
- the planned-dose rule (the newest open internal row, kept per disease until the disease is given);
- the customer type with its two dates and the open package rows, each used once (clause 3.6).

Only visits at the provider are supported (a predicted visit is a provider visit); the replay of a dose given elsewhere
stays in the table version.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

NA_DAY = -(2 ** 30)  # "no value" for a day number or any whole number of the tables
KIND_NEW_DISEASE, KIND_NO_SERIES_OPEN, KIND_SERIES_IN_PROGRESS = 0, 1, 2  # sorted like the kind names of the table version
KIND_NAMES = ("new_disease", "no_series_open", "series_in_progress")
CUSTOMER_TYPE_NAMES = ("none", "package", "single", "hybrid")  # codes 0 to 3, like survformer_sequence.TYPE_CODES
SIMULATED_COURSE_BASE = 10 ** 9  # courses of simulated doses are numbered from here; real courses are below it


@dataclass(frozen=True)
class RegimenTables:
    """The regimen rules as number tables (R regimens sorted by regimen_id, D diseases, K = largest dose number).

    - regimen_id [R], n_doses [R], available_from [R] (first day in use, NA_DAY if none), stops_from [R] (the day the regimen has stopped from, NA_DAY if none: it is in use on day d when available_from <= d < stops_from), wait_days [R] (waiting time after
      the last dose, 0 if none);
    - disease_matrix [R, D] (True if the regimen protects against the disease);
    - per dose, column k = dose number k + 1: dose_exists [R, K], interval_days, product_id, min_age_days, max_age_days
      [R, K] (NA_DAY if missing).
    Built by due_dates.numeric_regimen_tables. Example: a 3-dose regimen has dose_exists True in columns 0 to 2.
    """

    regimen_id: np.ndarray
    n_doses: np.ndarray
    available_from: np.ndarray
    wait_days: np.ndarray
    disease_matrix: np.ndarray
    dose_exists: np.ndarray
    interval_days: np.ndarray
    product_id: np.ndarray
    min_age_days: np.ndarray
    max_age_days: np.ndarray
    stops_from: np.ndarray | None = None  # the day each regimen has stopped from (NA_DAY if none); None = no regimen stops


@dataclass(frozen=True)
class NumericState:
    """What is known about one customer at the end of the day ``step_date`` (the numeric twin of due_dates.CustomerState).

    Days are day numbers. Arrays of doses (N known given doses): dose_regimen (row of the regimen tables), dose_no,
    dose_day (day given), dose_course (the course of the dose, an integer; simulated courses start at
    SIMULATED_COURSE_BASE). planned_dose_created_day [D]: creation day of the newest open planned-dose row of each disease
    (NA_DAY if none). first_package_day, first_single_day: first purchases known (NA_DAY if none). Open package rows
    (P rows, one per disease of a dose row): package_disease, package_created_day, package_row (a number that orders rows
    of equal creation day; each row is used once). real_data_cutoff_day: the last day whose real data may be used.
    candidates: the arrays of candidates_numeric for the state. Example: see tests/test_due_dates_numeric.py.
    """

    step_day: int
    last_provider_day: int
    birth_day: int
    real_data_cutoff_day: int
    dose_regimen: np.ndarray
    dose_no: np.ndarray
    dose_day: np.ndarray
    dose_course: np.ndarray
    planned_dose_created_day: np.ndarray
    first_package_day: int
    first_single_day: int
    package_disease: np.ndarray
    package_created_day: np.ndarray
    package_row: np.ndarray
    candidates: dict


def customer_type_code(first_package_day: int, first_single_day: int, day: int) -> int:
    """0 none, 1 package, 2 single, 3 hybrid from the first purchases on or before ``day``.
    Example: package bought on day 10, nothing else, day 20 -> 1."""
    package = first_package_day != NA_DAY and first_package_day <= day
    single = first_single_day != NA_DAY and first_single_day <= day
    return int(package) + 2 * int(single)


def candidates_numeric(tables: RegimenTables, birth_day: int, step_day: int, spell_start_day: int, dose_regimen: np.ndarray,
                       dose_no: np.ndarray, dose_day: np.ndarray, dose_course: np.ndarray,
                       planned_dose_created_day: np.ndarray) -> dict:
    """The candidates of one customer at one step date: the numeric twin of due_dates.candidates_at for one anchor.

    Input: the regimen tables; birth_day; step_day (the step date: doses given by its end are known); spell_start_day (the start of
    the waiting period: days_until_due_date is counted from it); the known doses (arrays); planned_dose_created_day [D].
    Output: a dict of arrays of length D (one slot per disease): is_candidate (a regimen of the disease is launched), kind
    (KIND_*), regimen_row, dose_no, product_id, n_doses, interval_days, min_age_days, max_age_days (NA_DAY if missing),
    course (course of the reference dose for a series in progress, -1 otherwise), due_day (NA_DAY if none),
    days_until_due_date, is_interval_missing, has_open_planned_dose, open_planned_dose_age_days, is_completed_regimen,
    n_doses_received, days_since_last_dose, waiting_time_end_day, is_within_launched_age_range,
    is_older_than_every_max_age, has_waiting_time_regimen.
    Example: a child of 100 days with no dose: every launched disease is new_disease, regimen_row of the regimen whose
    age range holds 100 days, due_day = birth_day + the youngest minimum age.
    """
    na = NA_DAY
    n_regimens, n_diseases = tables.disease_matrix.shape
    age = step_day - birth_day
    # --- launch plan and the age rules over the launched regimens of each disease --------------------------------
    stops = tables.stops_from if tables.stops_from is not None else np.full(n_regimens, na, dtype=np.int64)
    regimen_ok = ((tables.available_from == na) | (tables.available_from <= step_day)) & ((stops == na) | (stops > step_day))
    member = tables.disease_matrix & regimen_ok[:, None]  # the regimens in use on the step day, for each disease
    launched = member.any(axis=0)  # a disease is a candidate when a regimen of it is in use
    min_age, max_age = tables.min_age_days[:, 0], tables.max_age_days[:, 0]
    in_range = (age >= min_age) & (age <= max_age)
    too_young = age < min_age
    within = (member & in_range[:, None]).any(axis=0)
    older = ~(member & ~(age > max_age)[:, None]).any(axis=0)
    youngest_min_age = np.where(member, min_age[:, None], 2 ** 40).min(axis=0)
    has_waiting = (member & (tables.wait_days > 0)[:, None]).any(axis=0)
    # reference regimen without a series: the age range holds the customer (largest minimum age first), else the
    # smallest minimum age (too young), else the largest maximum age (too old); ties: the lowest regimen_id
    priority = np.where(in_range, 0, np.where(too_young, 1, 2))
    rank = np.where(in_range, -min_age, np.where(too_young, min_age, -max_age))
    order = np.lexsort((tables.regimen_id, rank, priority))
    reference_row = order[np.argmax(member[order], axis=0)]
    # --- history of each disease ------------------------------------------------------------------------------
    n_doses_known = len(dose_regimen)
    received = np.zeros(n_diseases, dtype=np.int64)
    completed = np.zeros(n_diseases, dtype=bool)
    last_day = np.full(n_diseases, na, dtype=np.int64)
    last_wait = np.zeros(n_diseases, dtype=np.int64)
    has_series = np.zeros(n_diseases, dtype=bool)
    series_row = np.zeros(n_diseases, dtype=np.int64)
    series_dose = np.zeros(n_diseases, dtype=np.int64)
    series_course = np.full(n_diseases, -1, dtype=np.int64)
    series_due = np.full(n_diseases, na, dtype=np.int64)
    series_missing = np.zeros(n_diseases, dtype=bool)
    if n_doses_known:
        covered = tables.disease_matrix[dose_regimen]  # [N, D]
        received = covered.sum(axis=0)
        done = dose_no >= tables.n_doses[dose_regimen]
        completed = (covered & done[:, None]).any(axis=0)
        by_time = np.lexsort((np.arange(n_doses_known), dose_no, dose_day))
        ordered = covered[by_time]
        seen = ordered.any(axis=0)
        newest = by_time[n_doses_known - 1 - np.argmax(ordered[::-1], axis=0)]
        last_day = np.where(seen, dose_day[newest], na)
        last_wait = np.where(seen, tables.wait_days[dose_regimen[newest]], 0)
        # series in progress: the last dose of each course, when the course is not finished and a next dose row exists
        by_course = np.lexsort((np.arange(n_doses_known), dose_day, dose_no, dose_course))
        sorted_course = dose_course[by_course]
        last_of_course = by_course[np.r_[sorted_course[1:] != sorted_course[:-1], True]]
        row, number = dose_regimen[last_of_course], dose_no[last_of_course]
        n_columns = tables.dose_exists.shape[1]
        number_c = np.minimum(number, n_columns - 1)
        ok = (number < tables.n_doses[row]) & (number >= 1) & (number <= n_columns - 1) \
            & tables.dose_exists[row, number_c] & tables.dose_exists[row, np.maximum(number - 1, 0)]
        previous_interval = tables.interval_days[row, np.maximum(number - 1, 0)]
        due = np.where(previous_interval == na, na, dose_day[last_of_course] + previous_interval)
        due_key = np.where(due == na, 10 ** 9, due)
        eligible = ok[:, None] & tables.disease_matrix[row]
        by_due = np.lexsort((np.arange(len(row)), tables.regimen_id[row], due_key))
        pick = eligible[by_due]
        has_series = pick.any(axis=0)
        chosen = by_due[np.argmax(pick, axis=0)]
        series_row = row[chosen]
        series_dose = number[chosen] + 1
        series_course = np.where(has_series, dose_course[last_of_course][chosen], -1)
        series_due = np.where(has_series, due[chosen], na)
        series_missing = has_series & (previous_interval[chosen] == na)
    never = received == 0
    kind = np.where(has_series, KIND_SERIES_IN_PROGRESS, np.where(never, KIND_NEW_DISEASE, KIND_NO_SERIES_OPEN))
    regimen_row = np.where(has_series, series_row, reference_row)
    column = np.where(has_series, series_dose - 1, 0)
    first_due = np.where(never, birth_day + youngest_min_age, na)
    due_day = np.where(has_series, series_due, first_due)
    has_open = planned_dose_created_day != na
    return {
        "is_candidate": launched, "kind": kind.astype(np.int8), "regimen_row": regimen_row,
        "dose_no": np.where(has_series, series_dose, 1), "product_id": tables.product_id[regimen_row, column],
        "n_doses": tables.n_doses[regimen_row], "interval_days": tables.interval_days[regimen_row, column],
        "min_age_days": tables.min_age_days[regimen_row, column], "max_age_days": tables.max_age_days[regimen_row, column],
        "course": np.where(has_series, series_course, -1), "due_day": due_day,
        "days_until_due_date": np.where(due_day == na, na, due_day - spell_start_day),
        "is_interval_missing": series_missing, "has_open_planned_dose": has_open,
        "open_planned_dose_age_days": np.where(has_open, step_day - planned_dose_created_day, na),
        "is_completed_regimen": completed, "n_doses_received": received,
        "days_since_last_dose": np.where(last_day == na, na, step_day - last_day),
        "waiting_time_end_day": np.where((last_day != na) & (last_wait > 0), last_day + last_wait, na),
        "is_within_launched_age_range": within, "is_older_than_every_max_age": older,
        "has_waiting_time_regimen": has_waiting,
    }


def update_numeric(tables: RegimenTables, state: NumericState, visit_day: int, given_slots) -> NumericState:
    """Move a customer state forward after a predicted visit at the provider: the numeric twin of due_dates.update_candidates.

    Input: the regimen tables, the state before the visit, visit_day (on or after state.step_day) and the slots (disease
    numbers) of the candidates given at the visit. Output: a new state; the old one is unchanged.
    Steps (the same as the table version, clauses 3.5 and 3.6):
    1. each given candidate is a dose of its reference dose; two diseases with the same reference dose are one dose;
    2. the doses are added (a new simulated course for a new_disease or no_series_open dose);
    3. every dose is a purchase: a package dose if an unused open package row of one of its diseases exists (the oldest
       creation day first, each row once), else a single dose; the first purchase days and the customer type follow;
    4. the planned-dose row of every disease of the given regimens is cleared;
    5. the candidates are rebuilt from all known doses at visit_day; days_until_due_date counts from visit_day.
    Example: a customer whose open package rows hold one row of disease 3; a predicted dose of disease 3 uses it, so
    first_package_day is set (if empty) and the row is gone; a second dose of disease 3 is a single dose.
    """
    na = NA_DAY
    cand = state.candidates
    slots = np.array(sorted(set(int(s) for s in given_slots)), dtype=np.int64)
    if len(slots) and not cand["is_candidate"][slots].all():
        raise ValueError("a given slot is not a candidate of the state")
    # order like the table version: kind name, regimen_id, disease; then one unit for each reference dose
    reg_id = tables.regimen_id[cand["regimen_row"][slots]]
    order = np.lexsort((slots, reg_id, cand["kind"][slots]))
    slots = slots[order]
    units, seen = [], set()
    for s in slots:
        series = cand["kind"][s] == KIND_SERIES_IN_PROGRESS
        key = (int(cand["course"][s]), int(cand["dose_no"][s])) if series else (-1 - int(cand["regimen_row"][s]), 1)
        if key not in seen:
            seen.add(key)
            units.append(int(s))
    new_regimen, new_no, new_course = [], [], []
    for s in units:
        row = int(cand["regimen_row"][s])
        series = cand["kind"][s] == KIND_SERIES_IN_PROGRESS
        new_regimen.append(row)
        new_no.append(int(cand["dose_no"][s]))
        new_course.append(int(cand["course"][s]) if series else SIMULATED_COURSE_BASE + row * 10 ** 6 + (visit_day + 10 ** 5))
    dose_regimen = np.concatenate([state.dose_regimen, np.array(new_regimen, dtype=np.int64)])
    dose_no = np.concatenate([state.dose_no, np.array(new_no, dtype=np.int64)])
    dose_day = np.concatenate([state.dose_day, np.full(len(units), visit_day, dtype=np.int64)])
    dose_course = np.concatenate([state.dose_course, np.array(new_course, dtype=np.int64)])
    # the customer type: every dose is a purchase
    first_package, first_single = state.first_package_day, state.first_single_day
    package_row = state.package_row
    package_disease, package_created = state.package_disease, state.package_created_day
    for row in new_regimen:
        usable = np.where(tables.disease_matrix[row][package_disease])[0]
        if len(usable):
            best = usable[np.lexsort((package_row[usable], package_created[usable]))[0]]
            gone = package_row[best]
            keep = package_row != gone
            package_disease, package_created, package_row = package_disease[keep], package_created[keep], package_row[keep]
            first_package = visit_day if first_package == na else first_package
        else:
            first_single = visit_day if first_single == na else first_single
    given_regimens = np.array(new_regimen, dtype=np.int64)
    given_diseases = tables.disease_matrix[given_regimens].any(axis=0) if len(units) else np.zeros(
        tables.disease_matrix.shape[1], dtype=bool)
    planned = np.where(given_diseases, na, state.planned_dose_created_day)
    candidates = candidates_numeric(tables, state.birth_day, visit_day, visit_day, dose_regimen, dose_no, dose_day,
                                    dose_course, planned)
    return replace(state, step_day=visit_day, last_provider_day=visit_day, dose_regimen=dose_regimen, dose_no=dose_no,
                   dose_day=dose_day, dose_course=dose_course, planned_dose_created_day=planned,
                   first_package_day=first_package, first_single_day=first_single, package_disease=package_disease,
                   package_created_day=package_created, package_row=package_row, candidates=candidates)
