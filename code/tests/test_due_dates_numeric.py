"""Equality of the numeric update_candidates (due_dates_numeric.py) with the table version (due_dates.update_candidates)."""
import time

import numpy as np
import pandas as pd
import pytest

from schedpred import config, due_dates as dd, due_dates_numeric as dn, preprocess_inputs as pi
from test_preprocess_inputs import _package_tables, _row, _state_of

T = pd.Timestamp
ORIGIN, TRAIN_START, DATA_END = T("2025-10-31"), T("2023-11-01"), T("2026-10-31")


def _compare(state: dd.CustomerState, numeric: dn.NumericState, tables, names, courses, origin=ORIGIN) -> int:
    """Every column of the candidates, the customer type and the open package rows must be equal. Returns the number of cells compared."""
    table = state.candidates.set_index("disease")
    cand = numeric.candidates
    assert set(table.index) == {names[i] for i in np.where(cand["is_candidate"])[0]}
    cells = 0

    def day(value):
        return pd.NA if value == dn.NA_DAY else origin + pd.Timedelta(days=int(value))

    def num(value):
        return pd.NA if value == dn.NA_DAY else int(value)

    for slot in np.where(cand["is_candidate"])[0]:
        row = table.loc[names[slot]]
        series = cand["kind"][slot] == dn.KIND_SERIES_IN_PROGRESS
        regimen_id = int(tables.regimen_id[cand["regimen_row"][slot]])
        expected = {
            "candidate_kind": dn.KIND_NAMES[cand["kind"][slot]], "regimen_id": regimen_id, "dose_no": int(cand["dose_no"][slot]),
            "product_id": num(cand["product_id"][slot]), "n_doses": num(cand["n_doses"][slot]),
            "interval_days": num(cand["interval_days"][slot]), "min_age_days": num(cand["min_age_days"][slot]),
            "max_age_days": num(cand["max_age_days"][slot]), "due_date": day(cand["due_day"][slot]),
            "days_until_due_date": num(cand["days_until_due_date"][slot]),
            "is_interval_missing": bool(cand["is_interval_missing"][slot]),
            "has_open_planned_dose": int(cand["has_open_planned_dose"][slot]),
            "open_planned_dose_age_days": num(cand["open_planned_dose_age_days"][slot]),
            "is_completed_regimen": bool(cand["is_completed_regimen"][slot]), "n_doses_received": int(cand["n_doses_received"][slot]),
            "days_since_last_dose": num(cand["days_since_last_dose"][slot]),
            "waiting_time_end_date": day(cand["waiting_time_end_day"][slot]),
            "is_within_launched_age_range": bool(cand["is_within_launched_age_range"][slot]),
            "is_older_than_every_max_age": bool(cand["is_older_than_every_max_age"][slot]),
            "has_waiting_time_regimen": bool(cand["has_waiting_time_regimen"][slot])}
        for column, value in expected.items():
            actual = row[column]
            assert (pd.isna(actual) and pd.isna(value)) or actual == value, (names[slot], column, actual, value)
            cells += 1
        course = int(cand["course"][slot])
        if series and course >= dn.SIMULATED_COURSE_BASE:
            rest = course - dn.SIMULATED_COURSE_BASE
            simulated = rest // 10 ** 6, rest % 10 ** 6 - 10 ** 5
            patient = f"{state.customer_id}#sim#{int(tables.regimen_id[simulated[0]])}#{(origin + pd.Timedelta(days=simulated[1])):%Y%m%d}"
        else:
            patient = courses[course] if series else None
        assert (patient is None and pd.isna(row.patient_regimen_id)) or row.patient_regimen_id == patient, (names[slot], "course")
        reference = f"{patient}#{int(cand['dose_no'][slot])}" if series else f"{state.customer_id}#new#{regimen_id}"
        assert row.reference_dose_id == reference, (names[slot], row.reference_dose_id, reference)
        cells += 2
    assert dn.CUSTOMER_TYPE_NAMES[dn.customer_type_code(numeric.first_package_day, numeric.first_single_day, numeric.step_day)] \
        == state.static["customer_type_at_step_date"]
    assert numeric.first_package_day == (dn.NA_DAY if pd.isna(state.first_package_date) else (state.first_package_date - origin).days)
    assert numeric.first_single_day == (dn.NA_DAY if pd.isna(state.first_single_date) else (state.first_single_date - origin).days)
    assert len(numeric.package_row) == len(state.open_package_rows) and numeric.step_day == (state.step_date - origin).days
    return cells + 4


def _random_chains(states, regimen, rng, n_steps=4):
    """Run each state through n_steps random predicted visits in both versions; compare after every step. Returns (steps, cells)."""
    tables, names = dd.numeric_regimen_tables(regimen, ORIGIN)
    steps = cells = 0
    for state in states:
        numeric, courses = dd.numeric_state_of(state, tables, names, ORIGIN)
        cells += _compare(state, numeric, tables, names, courses)
        for _ in range(n_steps):
            table = state.candidates
            kinds = table.candidate_kind.to_numpy()
            pool = table[kinds == "series_in_progress"]
            pool = pool if len(pool) and rng.random() < 0.7 else table
            chosen = list(rng.choice(len(pool), size=int(rng.integers(1, min(3, len(pool)) + 1)), replace=False))
            ids = list(pool.candidate_id.iloc[chosen])
            when = state.step_date + pd.Timedelta(days=int(rng.integers(0, 60)))
            state = dd.update_candidates(state, when, ids, regimen)
            slots = [names.index(i.split("#", 1)[1]) for i in ids]
            numeric = dn.update_numeric(tables, numeric, (when - ORIGIN).days, slots)
            courses = _courses_after(courses, state)
            cells += _compare(state, numeric, tables, names, courses)
            steps += 1
    return steps, cells


def _courses_after(courses, state):
    """Course names known to the numeric twin: the first ones come from the initial state, in order of appearance."""
    return courses


def test_numeric_equals_the_table_version_on_random_chains_of_the_synthetic_data(synthetic):
    states = pi.build_states(synthetic, ORIGIN, TRAIN_START, DATA_END)
    rng = np.random.default_rng(7)
    pick = [states[i] for i in rng.choice(len(states), size=min(60, len(states)), replace=False)]
    steps, cells = _random_chains(pick, synthetic["regimen"], rng)
    assert steps >= 100 and cells > 5000


def test_numeric_customer_type_examples():
    rows = [_row("A", 1, "2025-10-01", "2025-10-01", "package", "P1"), _row("A", 2, None, "2025-10-01", "package", "P1"),
            _row("A", 3, None, "2025-10-01", "package", "P1")]
    tables_pd = _package_tables([("A", "2025-10-01", None)], rows)
    state = _state_of(tables_pd, "A")
    tables, names = dd.numeric_regimen_tables(pi.regimen_catalog(tables_pd["regimen"], tables_pd["dose_history"]), ORIGIN)
    numeric, courses = dd.numeric_state_of(state, tables, names, ORIGIN)
    code = lambda n: dn.CUSTOMER_TYPE_NAMES[dn.customer_type_code(n.first_package_day, n.first_single_day, n.step_day)]
    assert code(numeric) == "package" and len(numeric.package_row) == 2
    after_a = dn.update_numeric(tables, numeric, 20, [names.index("A")])  # predicted dose 2 on 2025-11-20: a package dose
    assert code(after_a) == "package" and len(set(after_a.package_row)) == 1
    after_flu = dn.update_numeric(tables, after_a, 45, [names.index("Flu")])  # 2025-12-15: no row, a single dose
    assert code(after_flu) == "hybrid" and after_flu.first_single_day == 45
    after_last = dn.update_numeric(tables, after_flu, 81, [names.index("A")])  # 2026-01-20: the last package row, used once
    assert len(after_last.package_row) == 0 and code(after_last) == "hybrid"
    # single customer with a real package signed later, and baby B
    s_pd = _package_tables([("S", "2026-03-15", "2025-06-01")], [_row("S", 1, "2025-10-01", "2025-10-01", "single", None),
                                                                 _row("S", 2, None, "2025-10-01", "package", "P7")])
    single = _state_of(s_pd, "S")
    s_tables, s_names = dd.numeric_regimen_tables(pi.regimen_catalog(s_pd["regimen"], s_pd["dose_history"]), ORIGIN)
    s_num, _ = dd.numeric_state_of(single, s_tables, s_names, ORIGIN)
    assert code(s_num) == "single" and len(s_num.package_row) == 0 and s_num.first_package_day == dn.NA_DAY
    chain = dn.update_numeric(s_tables, s_num, 160, [s_names.index("A")])
    assert code(chain) == "single"
    b_pd = _package_tables([("B", "2025-12-01", "2025-10-01")], [_row("B", 1, "2025-10-01", "2025-10-01", "single", None),
                                                                 _row("B", 2, None, "2025-10-01", "package", "P9")])
    baby_b = _state_of(b_pd, "B")
    b_num, _ = dd.numeric_state_of(baby_b, s_tables, s_names, ORIGIN)
    assert code(b_num) == "single" and len(b_num.package_row) == 0
    assert code(dn.update_numeric(s_tables, b_num, 20, [s_names.index("A")])) == "single"


def test_each_package_row_is_used_once_in_the_numeric_version():
    rows = [_row("A", 1, "2025-10-01", "2025-10-01", "package", "P1"), _row("A", 2, None, "2025-10-01", "package", "P1")]
    tables_pd = _package_tables([("A", "2025-10-01", None)], rows)
    state = _state_of(tables_pd, "A")
    tables, names = dd.numeric_regimen_tables(pi.regimen_catalog(tables_pd["regimen"], tables_pd["dose_history"]), ORIGIN)
    numeric, _ = dd.numeric_state_of(state, tables, names, ORIGIN)
    first = dn.update_numeric(tables, numeric, 20, [names.index("A")])
    assert len(first.package_row) == 0 and first.first_single_day == dn.NA_DAY
    second = dn.update_numeric(tables, first, 50, [names.index("A")])
    assert second.first_single_day == 50


def test_numeric_is_faster_than_the_table_version(synthetic):
    states = pi.build_states(synthetic, ORIGIN, TRAIN_START, DATA_END)[:30]
    regimen = synthetic["regimen"]
    tables, names = dd.numeric_regimen_tables(regimen, ORIGIN)
    prepared = [dd.numeric_state_of(s, tables, names, ORIGIN)[0] for s in states]
    plan = [(s, s.candidates.candidate_id.iloc[0], names.index(s.candidates.disease.iloc[0])) for s in states]
    t0 = time.perf_counter()
    for s, cid, _ in plan:
        dd.update_candidates(s, s.step_date + pd.Timedelta(days=5), [cid], regimen)
    table_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    for n, (_, _, slot) in zip(prepared, plan):
        dn.update_numeric(tables, n, n.step_day + 5, [slot])
    numeric_seconds = time.perf_counter() - t0
    print(f"table {table_seconds / len(plan) * 1000:.1f} ms per update, numeric {numeric_seconds / len(plan) * 1000:.2f} ms per update")
    assert numeric_seconds < table_seconds


def test_numeric_equals_the_table_version_with_the_fixed_no_stop_date_and_no_maximum_age(synthetic):
    """The cleaned tables have no empty use date or maximum age: 2099-12-31 for a regimen still in use and 54,750 days for no
    maximum age. Both versions must still agree."""
    data = dict(synthetic)
    regimen = synthetic["regimen"].copy()
    regimen["regimen_last_use_date"] = pd.to_datetime(regimen.regimen_last_use_date).fillna(config.NO_STOP_DATE)
    no_limit = regimen.regimen_id.isin(regimen.regimen_id.drop_duplicates().iloc[::2])
    regimen.loc[no_limit, "max_age_days"] = config.NO_MAX_AGE_DAYS
    data["regimen"] = regimen
    states = pi.build_states(data, ORIGIN, TRAIN_START, DATA_END)
    rng = np.random.default_rng(11)
    pick = [states[i] for i in rng.choice(len(states), size=min(40, len(states)), replace=False)]
    steps, cells = _random_chains(pick, regimen, rng)
    assert steps >= 60 and cells > 3000
