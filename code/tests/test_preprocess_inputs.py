import pandas as pd
import pytest

from schedpred import config, due_dates as dd, preprocess_inputs as pi, schema

T = pd.Timestamp
ORIGIN, TRAIN_START, DATA_END = T("2025-10-31"), T("2023-11-01"), T("2026-10-31")


def _visits(rows):
    return pd.DataFrame([{"customer_id": c, "visit_date": T(d), "source": s} for c, d, s in rows])


def _cust(*ids):
    return pd.DataFrame({"customer_id": list(ids), "sample_weight": 2.0})


def test_spell_crossing_origin_gives_train_and_test_rows():
    sp = pi.spells(_visits([("k1", "2025-09-01", "provider"), ("k1", "2025-12-10", "provider")]), _cust("k1"),
                   ORIGIN, TRAIN_START, DATA_END)
    tr = sp[(sp.split == "train") & (sp.start_date == T("2025-09-01"))].iloc[0]
    te = sp[sp.split == "test"].iloc[0]
    assert (tr.duration_days, tr.event) == (60, 0)
    assert (te.duration_days, te.event, te.days_waited_at_origin) == (100, 1, 60)
    assert tr.spell_id != te.spell_id


def test_spell_open_at_train_start_keeps_days_before_training_start_and_external_does_not_end_spell():
    v = _visits([("k1", "2023-06-01", "provider"), ("k1", "2023-12-01", "external"),
                 ("k1", "2024-01-15", "provider")])
    sp = pi.spells(v, _cust("k1"), ORIGIN, TRAIN_START, DATA_END)
    first = sp[sp.start_date == T("2023-06-01")].iloc[0]
    assert (first.days_before_training_start, first.duration_days, first.event) == (153, 228, 1)


def test_long_spell_becomes_later():
    sp = pi.spells(_visits([("k1", "2024-01-01", "provider"), ("k1", "2026-06-01", "provider")]), _cust("k1"),
                   ORIGIN, TRAIN_START, DATA_END)
    te = sp[sp.split == "test"].iloc[0]
    assert (te.duration_days, te.event) == (731, 0)


def test_part3_columns_match_schema():
    for name, table in schema.PART3_TABLES.items():
        theirs = list(table.column_names)
        mine = [c for c in pi.PART3_COLUMNS[name] if c in theirs or c not in pi.PENDING_IN_SCHEMA.get(name, ())]
        assert mine == theirs, name


@pytest.fixture(scope="module")
def part3(synthetic):
    return pi.build_all(synthetic, ORIGIN, TRAIN_START, DATA_END)


def test_synthetic_part3_follows_contract(part3):
    for name, table in schema.PART3_TABLES.items():
        pending = [c for c in pi.PENDING_IN_SCHEMA.get(name, ()) if c not in table.column_names]
        df = part3[name].drop(columns=pending)
        assert schema.validate_frame(df, table) == [], name


def test_candidates_labels_only_on_train_and_known_visits(part3):
    c, sp = part3["candidates"], part3["spells"]
    test_ids = set(sp.loc[sp.split == "test", "spell_id"])
    assert c[c.spell_id.isin(test_ids)].is_given_at_next_visit.isna().all()
    assert c[~c.spell_id.isin(test_ids)].is_given_at_next_visit.notna().all()
    assert c.is_given_at_next_visit.sum() > 0
    assert part3["visits"].loc[part3["visits"].visit_date > ORIGIN, "is_entered_before_origin"].eq(False).all()


def test_build_states_and_chain(synthetic, part3):
    states = pi.build_states(synthetic, ORIGIN, TRAIN_START, DATA_END)
    n_test = (part3["spells"].split == "test").sum()
    assert len(states) == n_test
    s = next(x for x in states if (x.candidates.candidate_kind == "series_in_progress").any())
    assert s.step_date == ORIGIN and (s.visits.visit_date <= ORIGIN).all()
    assert s.days_waited == (ORIGIN - s.last_provider_visit).days
    cid = s.candidates[s.candidates.candidate_kind == "series_in_progress"].candidate_id.iloc[0]
    before = s.candidates.set_index("candidate_id").loc[cid]
    s2 = dd.update_candidates(s, ORIGIN + pd.Timedelta(days=5), [cid], synthetic["regimen"])
    after = s2.candidates.set_index("candidate_id").loc[cid]  # no disease leaves the list
    assert len(s2.candidates) == len(s.candidates) and after.n_doses_received > before.n_doses_received
    assert after.days_since_last_dose == 0


def test_states_at_rejects_after_origin(synthetic):
    with pytest.raises(ValueError):
        pi.states_at(synthetic, pd.DataFrame({"customer_id": ["x"], "step_date": [T("2026-01-01")]}), ORIGIN, DATA_END)


def test_states_carry_known_doses_with_due_dates(synthetic):
    states = pi.build_states(synthetic, ORIGIN, TRAIN_START, DATA_END)
    s = next(x for x in states if (x.doses.dose_no > 1).any())
    assert list(s.doses.columns) == list(dd.STATE_DOSE_COLUMNS) and (s.doses.completed_on <= ORIGIN).all()
    later = s.doses[s.doses.dose_no > 1]
    assert later.due_date.notna().any()
    cid = s.candidates.candidate_id.iloc[0]
    s2 = dd.update_candidates(s, ORIGIN + pd.Timedelta(days=3), [cid], synthetic["regimen"])
    assert len(s2.doses) == len(s.doses) + 1 and s2.doses.completed_on.iloc[-1] == ORIGIN + pd.Timedelta(days=3)


def test_part3_files_read_back_with_pandas(part3, tmp_path):
    for name, df in part3.items():
        df.to_parquet(tmp_path / f"{name}.parquet", index=False)
        back = pd.read_parquet(tmp_path / f"{name}.parquet")
        assert len(back) == len(df), name
    v = pd.read_parquet(tmp_path / "visits.parquet")
    assert isinstance(list(v.diseases.iloc[0]), list)


def _dose_tables():
    reg = pd.DataFrame([{"regimen_id": 1, "dose_no": k, "n_doses": 3, "product_id": 10, "disease_list": "A",
                         "interval_days": iv, "min_age_days": 0, "max_age_days": 5000}
                        for k, iv in ((1, 30), (2, 60), (3, None))]).astype({"interval_days": "Int64"})
    rows = [("d1", 1, "2025-08-01", "2025-08-01 09:00", "internal"),
            ("d2", 2, "2025-09-01", "2025-09-01 09:00", "internal"),
            ("d3", 3, "2025-10-01", "2025-10-20 09:00", "external")]
    dh = pd.DataFrame([{"dose_id": i, "customer_id": "k1", "patient_regimen_id": "p1", "regimen_id": 1,
                        "dose_no": k, "vaccine_id": 10, "source": src, "completed_on": T(c),
                        "schedule_created_at": T(s)} for i, k, c, s, src in rows])
    return {"dose_history": dh, "regimen": reg}


def test_doses_at_day_boundaries_and_due_dates():
    tabs = _dose_tables()
    anchors = pd.DataFrame({"anchor_id": ["before", "on", "entered"], "customer_id": "k1",
                            "step_date": [T("2025-08-31"), T("2025-09-01"), T("2025-10-20")]})
    out = pi.doses_at(tabs, anchors, ORIGIN, DATA_END)
    assert list(out.columns) == ["anchor_id", "customer_id", "step_date", *dd.STATE_DOSE_COLUMNS]
    n = out.groupby("anchor_id").size()
    assert (n["before"], n["on"], n["entered"]) == (1, 2, 3)  # dose 2 counts on its own day
    on = out[out.anchor_id == "on"].set_index("dose_no")
    assert pd.isna(on.loc[1, "due_date"]) and on.loc[2, "due_date"] == T("2025-08-31")
    ext = out[(out.anchor_id == "entered") & (out.dose_no == 3)].iloc[0]
    assert ext.due_date == T("2025-10-31")
    # the external dose given 2025-10-01 is not known on 2025-10-19 (entered 2025-10-20)
    mid = pi.doses_at(tabs, pd.DataFrame({"customer_id": ["k1"], "step_date": [T("2025-10-19")]}), ORIGIN, DATA_END)
    assert set(mid.dose_no) == {1, 2}
    with pytest.raises(ValueError):
        pi.doses_at(tabs, pd.DataFrame({"customer_id": ["k1"], "step_date": [T("2025-11-01")]}), ORIGIN, DATA_END)


def test_states_at_uses_doses_at(synthetic):
    states = pi.build_states(synthetic, ORIGIN, TRAIN_START, DATA_END)[:50]
    anchors = pd.DataFrame({"customer_id": [s.customer_id for s in states], "step_date": ORIGIN})
    direct = pi.doses_at(synthetic, anchors, ORIGIN, DATA_END)
    for i, s in enumerate(states):
        want = direct[direct.anchor_id == str(i)][list(dd.STATE_DOSE_COLUMNS)].reset_index(drop=True)
        pd.testing.assert_frame_equal(s.doses.reset_index(drop=True), want, check_dtype=False)


# --- entered_in_system_date, the launch plan, the label per disease and the coverage ---------------


def test_visits_carry_entered_in_system_date_and_visits_entered_by_filters_on_it():
    dh = pd.DataFrame([
        {"customer_id": "k1", "completed_on": T("2025-06-02 09:00"), "source": "external", "vaccine_id": 1,
         "disease_list": "Flu", "schedule_created_at": T("2026-01-15 10:00")},
        {"customer_id": "k1", "completed_on": T("2025-09-01 09:00"), "source": "internal", "vaccine_id": 2,
         "disease_list": "Flu", "schedule_created_at": T("2025-09-01 08:00")}])
    v = pi.visits(dh, ORIGIN, DATA_END).set_index("visit_date")
    assert v.loc[T("2025-06-02"), "entered_in_system_date"] == T("2026-01-15") and not v.loc[T("2025-06-02"), "is_entered_before_origin"]
    assert v.loc[T("2025-09-01"), "entered_in_system_date"] == T("2025-09-01") and v.loc[T("2025-09-01"), "is_entered_before_origin"]
    seen = pi.visits_entered_by(v.reset_index(), ORIGIN)
    assert list(seen.visit_date) == [T("2025-09-01")]  # the outside visit is entered after the origin
    later = pi.visits_entered_by(v.reset_index(), T("2026-02-01"))
    assert len(later) == 2


def test_regimen_catalog_launch_month_and_product_and_launch_plan():
    reg = pd.DataFrame({"regimen_id": [1, 2, 3], "dose_no": 1, "n_doses": 1, "product_id": pd.array([pd.NA] * 3, dtype="Int64"),
                        "disease_list": ["Flu", "Flu", "EV71"],
                        "regimen_created_at": pd.to_datetime(["2020-03-10", "2026-06-05", "2026-08-20"])})
    dh = pd.DataFrame({"regimen_id": [2, 2, 1, 1, 1], "vaccine_id": [7, 7, 5, 5, 6], "source": "internal",
                       "completed_on": pd.to_datetime(["2025-09-12", "2025-09-20", "2024-01-01", "2024-02-01", "2024-03-01"])})
    cat = pi.regimen_catalog(reg, dh).set_index("regimen_id")
    assert cat.loc[2, "launch_date"] == T("2025-09-01")  # a dose exists before regimen_created_at: its month wins
    assert cat.loc[3, "launch_date"] == T("2026-08-01")  # no dose: the month of regimen_created_at
    assert cat.loc[1, "product_id"] == 5 and cat.loc[2, "product_id"] == 7
    plan = pi.launch_plan(cat.reset_index(), ORIGIN)
    assert list(plan.regimen_id) == [3] and bool(plan.iloc[0].is_new_disease)


def test_label_is_per_disease_and_coverage_counts_pairs():
    reg = pd.DataFrame([{"regimen_id": 1, "dose_no": 1, "n_doses": 1, "product_id": 10, "disease_list": "Flu",
                         "interval_days": pd.NA, "min_age_days": 0, "max_age_days": 40000}]).astype({"interval_days": "Int64"})
    cust = pd.DataFrame({"customer_id": ["k1"], "birth_date": T("1990-01-01"), "first_package_date": pd.NaT,
                         "first_single_date": T("2023-01-01"), "sample_weight": 2.0})
    dh = pd.DataFrame([{"dose_id": "d1", "customer_id": "k1", "patient_regimen_id": "p1", "regimen_id": 1, "dose_no": 1,
                        "vaccine_id": 99, "source": "internal", "completed_on": T("2025-10-10 09:00"),
                        "schedule_created_at": T("2025-10-10 09:00"), "disease_list": "Flu | Polio"}])
    sp = pd.DataFrame({"customer_id": ["k1"], "spell_id": ["k1#a#train"], "start_date": T("2025-09-01"),
                       "end_date": T("2025-10-10"), "event": 1, "split": "train"})
    c = pi.spell_candidates(sp, dh, reg, cust, ORIGIN)
    assert list(c.disease) == ["Flu"] and c.is_given_at_next_visit.iloc[0] == 1  # given with another product (99): still a hit
    cov = pi.candidate_coverage(sp, c, dh).set_index(["split", "measure"]).value
    assert cov[("train", "true_pairs")] == 2 and cov[("train", "pairs_in_candidates")] == 1  # Polio has no regimen row
    assert cov[("train", "coverage")] == pytest.approx(0.5)
    missed = pi.missed_doses(sp, c, dh, reg, cust)
    assert list(missed.disease) == ["Polio"] and list(missed.reason) == ["no_regimen_for_disease"]


def test_extended_sample_holds_the_base_sample_and_new_customers():
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location("preprocess_inputs_run", pathlib.Path(__file__).parents[1] / "scripts" / "preprocess_inputs_run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    cust = pd.DataFrame({"customer_id": [f"k{i:04d}" for i in range(1000)]})
    base = run.sample_customers(cust, 100, 6140)
    big = run.extended_sample(cust, 250, 100, 6140)
    assert len(big) == 250 and base <= big and big == run.extended_sample(cust, 250, 100, 6140)


def test_open_planned_doses_at_uses_the_latest_open_row_like_the_candidate_table():
    dh = pd.DataFrame([
        {"dose_id": "d1", "customer_id": "k1", "patient_regimen_id": "p1", "regimen_id": 1, "dose_no": 4, "vaccine_id": 1,
         "source": "internal", "completed_on": pd.NaT, "schedule_created_at": T("2021-01-05 10:00")},
        {"dose_id": "d2", "customer_id": "k1", "patient_regimen_id": "p2", "regimen_id": 2, "dose_no": 1, "vaccine_id": 2,
         "source": "internal", "completed_on": pd.NaT, "schedule_created_at": T("2025-10-10 09:00")},
        {"dose_id": "d3", "customer_id": "k1", "patient_regimen_id": "p3", "regimen_id": 3, "dose_no": 1, "vaccine_id": 3,
         "source": "external", "completed_on": pd.NaT, "schedule_created_at": T("2025-10-25 09:00")},
        {"dose_id": "d4", "customer_id": "k2", "patient_regimen_id": "p4", "regimen_id": 1, "dose_no": 1, "vaccine_id": 1,
         "source": "internal", "completed_on": T("2025-09-01"), "schedule_created_at": T("2025-09-01 08:00")},
        {"dose_id": "d5", "customer_id": "k3", "patient_regimen_id": "p5", "regimen_id": 2, "dose_no": 1, "vaccine_id": 2,
         "source": "internal", "completed_on": pd.NaT, "schedule_created_at": T("2025-11-02 09:00")}])
    out = pi.open_planned_doses_at(dh, ["k1", "k2", "k3"], ORIGIN).set_index("customer_id")
    assert out.loc["k1", "has_open_planned_dose"] and out.loc["k1", "newest_open_planned_dose_age_days"] == 21  # latest internal open row
    assert not out.loc["k2", "has_open_planned_dose"] and pd.isna(out.loc["k2", "newest_open_planned_dose_age_days"])  # given
    assert not out.loc["k3", "has_open_planned_dose"]  # created after the date


def test_open_planned_doses_at_equals_the_smallest_planned_dose_age_of_the_candidates(synthetic, part3):
    sp, c = part3["spells"], part3["candidates"]
    te = sp[sp.split == "test"].set_index("spell_id").customer_id
    ct = c[c.spell_id.isin(te.index)].assign(customer_id=lambda x: x.spell_id.map(te))
    smallest = ct.groupby("customer_id").open_planned_dose_age_days.min()
    out = pi.open_planned_doses_at(synthetic["dose_history"], te.unique(), ORIGIN).set_index("customer_id")
    both = pd.DataFrame({"candidates": smallest.astype("float"), "helper": out.newest_open_planned_dose_age_days.astype("float")}).dropna()
    assert len(both) > 0 and (both.candidates == both.helper).all()
    assert smallest.notna().sum() == out.newest_open_planned_dose_age_days.notna().sum()


# --- customer type and purchases in the state (clause 3.6) -------------

def _package_tables(customers, rows):
    """Tiny part 2 tables: disease A (a 3-dose series) and flu (one dose); rows are dose rows (see _row)."""
    regimen = pd.DataFrame([
        {"regimen_id": 1, "dose_no": k, "n_doses": 3, "product_id": 10, "disease_list": "A",
         "interval_days": 30 if k < 3 else pd.NA, "min_age_days": 42, "max_age_days": 4000,
         "regimen_created_at": T("2020-01-01")} for k in (1, 2, 3)]
        + [{"regimen_id": 9, "dose_no": 1, "n_doses": 1, "product_id": 90, "disease_list": "Flu",
            "interval_days": pd.NA, "min_age_days": 177, "max_age_days": 4000, "regimen_created_at": T("2020-01-01")}])
    regimen = regimen.astype({"interval_days": "Int64", "product_id": "Int64"})
    customer = pd.DataFrame([{"customer_id": c, "birth_date": T("2025-06-01"), "sample_weight": 2.0,
                              "first_package_date": fp and T(fp) or pd.NaT,
                              "first_single_date": fs and T(fs) or pd.NaT} for c, fp, fs in customers])
    return {"customer": customer, "regimen": regimen, "dose_history": pd.DataFrame(rows)}


def _row(customer_id, dose_no, completed, created, payment, package_id, regimen_id=1):
    return {"dose_id": f"{customer_id}-{regimen_id}-{dose_no}", "customer_id": customer_id,
            "patient_regimen_id": f"{customer_id}-r{regimen_id}", "regimen_id": regimen_id, "dose_no": dose_no,
            "vaccine_id": regimen_id * 10, "disease_list": "A" if regimen_id == 1 else "Flu", "source": "internal", "completed_on": T(completed) if completed else pd.NaT,
            "schedule_created_at": T(created), "payment_type": payment, "package_id": package_id}


def _state_of(tables, customer_id, step_date="2025-10-31", cutoff=None):
    anchors = pd.DataFrame({"customer_id": [customer_id], "step_date": [T(step_date)],
                            "real_data_cutoff_date": [T(cutoff or step_date)]})
    return pi.states_at(tables, anchors, ORIGIN, DATA_END)[0]


def test_baby_a_package_then_flu_then_last_package_dose():
    rows = [_row("A", 1, "2025-10-01", "2025-10-01", "package", "P1"), _row("A", 2, None, "2025-10-01", "package", "P1"),
            _row("A", 3, None, "2025-10-01", "package", "P1")]
    tables = _package_tables([("A", "2025-10-01", None)], rows)
    s = _state_of(tables, "A")
    assert s.static["customer_type_at_step_date"] == "package"
    assert s.real_data_cutoff_date == ORIGIN and s.first_package_date == T("2025-10-01") and pd.isna(s.first_single_date)
    assert sorted(s.open_package_rows.dose_id) == ["A-1-2", "A-1-3"] and set(s.open_package_rows.disease) == {"A"}
    s2 = dd.update_candidates(s, "2025-11-20", ["A#A"], tables["regimen"])  # predicted dose 2: uses the oldest open row
    assert s2.static["customer_type_at_step_date"] == "package" and list(s2.open_package_rows.dose_id) == ["A-1-3"]
    assert s2.step_date == T("2025-11-20") and s2.real_data_cutoff_date == ORIGIN  # two dates stay apart
    s3 = dd.update_candidates(s2, "2025-12-15", ["A#Flu"], tables["regimen"])  # no flu row: a single dose
    assert s3.static["customer_type_at_step_date"] == "hybrid" and s3.first_single_date == T("2025-12-15")
    s4 = dd.update_candidates(s3, "2026-01-20", ["A#A"], tables["regimen"])  # the last package row, used once
    assert len(s4.open_package_rows) == 0 and s4.static["customer_type_at_step_date"] == "hybrid"


def test_each_package_row_is_used_once():
    rows = [_row("A", 1, "2025-10-01", "2025-10-01", "package", "P1"), _row("A", 2, None, "2025-10-01", "package", "P1")]
    tables = _package_tables([("A", "2025-10-01", None)], rows)
    s = _state_of(tables, "A")
    first = dd.update_candidates(s, "2025-11-20", ["A#A"], tables["regimen"])
    assert len(first.open_package_rows) == 0 and first.first_single_date is pd.NaT  # package used
    second = dd.update_candidates(first, "2025-12-20", ["A#A"], tables["regimen"])  # no row left: single
    assert second.first_single_date == T("2025-12-20") and second.static["customer_type_at_step_date"] == "hybrid"


def test_single_customer_with_a_later_real_package_stays_single_in_the_chain():
    rows = [_row("S", 1, "2025-10-01", "2025-10-01", "single", None), _row("S", 2, None, "2025-10-01", "package", "P7")]
    tables = _package_tables([("S", "2026-03-15", "2025-06-01")], rows)  # the contract is signed after the cut-off
    s = _state_of(tables, "S")
    assert s.static["customer_type_at_step_date"] == "single" and pd.isna(s.first_package_date)
    assert len(s.open_package_rows) == 0
    s2 = dd.update_candidates(s, "2026-04-20", ["S#A"], tables["regimen"])
    assert s2.static["customer_type_at_step_date"] == "single" and pd.isna(s2.first_package_date)


def test_baby_b_row_with_a_contract_id_written_later_is_not_a_package_row():
    rows = [_row("B", 1, "2025-10-01", "2025-10-01", "single", None), _row("B", 2, None, "2025-10-01", "package", "P9")]
    tables = _package_tables([("B", "2025-12-01", "2025-10-01")], rows)  # package signed on 2025-12-01
    s = _state_of(tables, "B")
    assert s.static["customer_type_at_step_date"] == "single" and len(s.open_package_rows) == 0
    anchors = pd.DataFrame({"anchor_id": ["0"], "customer_id": ["B"], "real_data_cutoff_date": [ORIGIN]})
    unfiltered = pi.open_package_rows_at(tables["dose_history"], tables["customer"], tables["regimen"], anchors,
                                         require_first_package_date=False)
    assert len(unfiltered) == 1  # the filter (c) is what removed it
    s2 = dd.update_candidates(s, "2025-11-20", ["B#A"], tables["regimen"])
    assert s2.static["customer_type_at_step_date"] == "single" and pd.isna(s2.first_package_date)


def test_no_purchase_or_contract_after_the_cutoff_is_used_and_training_uses_the_spell_cutoff():
    rows = [_row("C", 1, "2025-04-01", "2025-04-01", "package", "P1"),
            _row("C", 2, None, "2025-04-01", "package", "P1"),     # created before the spell start
            _row("C", 3, None, "2025-06-01", "package", "P1")]     # created after the spell start
    tables = _package_tables([("C", "2025-04-01", None)], rows)
    s = _state_of(tables, "C", step_date="2025-05-01")  # training: cut-off = the first day of the waiting period
    assert s.real_data_cutoff_date == T("2025-05-01") and list(s.open_package_rows.dose_id) == ["C-1-2"]
    late = _package_tables([("C", "2025-06-01", None)], rows)  # first package bought after the spell start
    s_late = _state_of(late, "C", step_date="2025-05-01")
    assert pd.isna(s_late.first_package_date) and s_late.static["customer_type_at_step_date"] == "none"
    assert len(s_late.open_package_rows) == 0


# --- open_planned_doses_at: no open row, one customer, one date per customer, NaT ---

def _planned_rows():
    def r(c, created, completed=None, source="internal"):
        return {"dose_id": f"{c}-{created}", "customer_id": c, "source": source, "completed_on": T(completed) if completed else pd.NaT,
                "schedule_created_at": T(created)}
    return pd.DataFrame([r("k1", "2021-01-05"), r("k1", "2025-10-10"), r("k2", "2025-08-01", "2025-09-01"), r("k3", "2025-10-30", source="external")])


def test_open_planned_doses_at_a_date_with_nobody_open_gives_false_and_empty():
    out = pi.open_planned_doses_at(_planned_rows(), ["k2", "k3"], T("2025-10-31"))  # k2 given, k3 external
    assert out.has_open_planned_dose.tolist() == [False, False] and out.newest_open_planned_dose_age_days.isna().all()
    assert out.newest_open_planned_dose_age_days.dtype == "Int64"
    none = pi.open_planned_doses_at(_planned_rows().iloc[0:0], ["k1"], T("2025-10-31"))
    assert none.has_open_planned_dose.tolist() == [False] and none.newest_open_planned_dose_age_days.isna().all()


def test_open_planned_doses_at_one_customer_21_days_example():
    out = pi.open_planned_doses_at(_planned_rows(), ["k1"], T("2025-10-31"))
    assert len(out) == 1 and out.has_open_planned_dose.iloc[0] and out.newest_open_planned_dose_age_days.iloc[0] == 21


def test_open_planned_doses_at_one_date_per_customer_equals_one_date_at_a_time():
    rows = _planned_rows()
    ids = ["k1", "k1", "k2", "k3", "k1"]
    dates = [T("2025-10-31"), T("2025-10-05"), T("2025-08-15"), T("2025-10-31"), T("2021-01-05")]
    many = pi.open_planned_doses_at(rows, ids, dates)
    assert many.customer_id.tolist() == ids and many.date.tolist() == dates
    for i, (k, day) in enumerate(zip(ids, dates)):
        one = pi.open_planned_doses_at(rows, [k], day).iloc[0]
        assert many.has_open_planned_dose.iloc[i] == one.has_open_planned_dose
        a, b = many.newest_open_planned_dose_age_days.iloc[i], one.newest_open_planned_dose_age_days
        assert (pd.isna(a) and pd.isna(b)) or a == b
    # k1 on 2025-10-05: only the row of 2021-01-05 exists -> 1,734 days; k2 on 2025-08-15: row created 08-01, not given -> 14
    assert many.newest_open_planned_dose_age_days.iloc[1] == (T("2025-10-05") - T("2021-01-05")).days
    assert many.newest_open_planned_dose_age_days.iloc[2] == 14


def test_open_planned_doses_at_nat_date_and_wrong_length():
    out = pi.open_planned_doses_at(_planned_rows(), ["k1", "k1"], [pd.NaT, T("2025-10-31")])
    assert out.has_open_planned_dose.tolist() == [False, True] and pd.isna(out.newest_open_planned_dose_age_days.iloc[0])
    with pytest.raises(ValueError):
        pi.open_planned_doses_at(_planned_rows(), ["k1", "k2"], [T("2025-10-31")])


# --- the product of the reference dose has one definition (clause 3.4) ---------------------------

def test_product_of_the_reference_dose_is_equal_in_the_candidate_table_and_in_the_state_after_steps(synthetic, part3):
    cand = part3["candidates"].merge(part3["spells"][["spell_id", "customer_id", "split"]], on="spell_id")
    test_candidates = cand[cand.split.eq("test")].set_index(["customer_id", "disease"]).product_id
    states = pi.build_states(synthetic, ORIGIN, TRAIN_START, DATA_END)[:80]
    in_state = pd.concat([s.candidates.assign(customer_id=s.customer_id) for s in states]).set_index(["customer_id", "disease"]).product_id
    both = pd.concat([test_candidates.rename("table"), in_state.rename("state")], axis=1, join="inner")
    assert len(both) > 1000
    assert ((both.table.fillna(-1)) != (both.state.fillna(-1))).sum() == 0
    s = next(x for x in states if (x.candidates.candidate_kind == "series_in_progress").any())
    cid = s.candidates[s.candidates.candidate_kind == "series_in_progress"].candidate_id.iloc[0]
    after = dd.update_candidates(s, ORIGIN + pd.Timedelta(days=5), [cid], synthetic["regimen"])
    assert after.candidates.product_id.notna().sum() >= s.candidates.product_id.notna().sum() - 2


def test_a_regimen_table_without_product_is_refused_instead_of_giving_empty_products(synthetic):
    states = pi.build_states(synthetic, ORIGIN, TRAIN_START, DATA_END)[:1]
    empty = synthetic["regimen"].assign(product_id=pd.NA)
    with pytest.raises(ValueError, match="product_id"):
        dd.update_candidates(states[0], ORIGIN + pd.Timedelta(days=1), [], empty)
    with pytest.raises(ValueError, match="product_id"):
        dd.numeric_regimen_tables(empty, ORIGIN)


def test_the_catalogued_regimen_keeps_the_product_when_the_dose_history_is_cut_to_some_customers(synthetic):
    whole = pi.regimen_catalog(synthetic["regimen"].assign(product_id=pd.NA).drop(columns="regimen_created_at"), synthetic["dose_history"])
    ids = synthetic["dose_history"].customer_id.drop_duplicates().iloc[:50]
    cut = {"customer": synthetic["customer"], "dose_history": synthetic["dose_history"][lambda d: d.customer_id.isin(ids)], "regimen": whole}
    states = pi.build_states(cut, ORIGIN, TRAIN_START, DATA_END)
    full = {"customer": synthetic["customer"], "dose_history": synthetic["dose_history"], "regimen": whole}
    reference = {s.customer_id: s for s in pi.build_states(full, ORIGIN, TRAIN_START, DATA_END)}
    assert states
    for s in states:
        a = s.candidates.set_index("disease").product_id.fillna(-1)
        b = reference[s.customer_id].candidates.set_index("disease").product_id.fillna(-1)
        assert (a == b).all()


def test_a_dose_given_elsewhere_in_the_future_is_not_in_the_history_even_if_its_row_was_created_earlier():
    """An external dose given on 2024-11-03 whose row was created on 2024-09-30: at the step date 2024-09-30 it has not happened yet."""
    ext = _row("K", 1, "2024-11-03", "2024-09-30", None, None)
    ext["source"] = "external"
    rows = [_row("K", 1, "2024-07-27", "2024-07-27", "single", None), _row("K", 2, "2024-09-30", "2024-09-30", "single", None), ext]
    tables = _package_tables([("K", None, "2024-07-27")], rows)
    v = pi.visits(tables["dose_history"], ORIGIN, DATA_END).set_index("visit_date")
    assert v.loc[T("2024-11-03"), "entered_in_system_date"] == T("2024-11-03")  # the later of the given day and the row creation day
    assert len(pi.visits_entered_by(v.reset_index(), T("2024-09-30"))) == 2
    state = _state_of(tables, "K", step_date="2024-09-30")
    assert len(state.visits) == 2 and state.visits.visit_date.max() == T("2024-09-30")
