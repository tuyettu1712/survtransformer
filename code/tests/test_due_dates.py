import numpy as np
import pandas as pd
import pytest

from schedpred import due_dates as dd

ORIGIN = pd.Timestamp("2025-10-31")
T = pd.Timestamp
FLU, TD, HEPB, MEN = "Cúm", "Td", "HepB", "MenB"


def regimen_table() -> pd.DataFrame:
    """Small regimen table: infant series A (two products), single dose B, HepB (infant and adult), a Td-like
    regimen with a waiting time after its last dose, flu, and a primary series with a one-dose booster."""
    rows = []
    for rid, n, intervals, dis, prod, lo, hi, active in (
        (1, 3, (30, 60, None), "A", 10, 42, 2000, True),       # infant series, ends at age 2000 days
        (2, 1, (None,), "B", 20, 365, 50 * 365, True),          # single dose from age 1 year
        (4, 2, (30, None), "A", 40, 42, 2000, True),            # another product for disease A
        (5, 2, (30, None), "C", 50, 42, 2000, False),           # regimen 5 stays in the table: the in-use rule needs dates, not a flag
        (6, 3, (30, 60, None), HEPB, 60, 0, 30000, True),       # infant hepatitis B series
        (7, 3, (30, 150, None), HEPB, 70, 6570, 30000, True),   # adult hepatitis B series
        (8, 2, (30, 3650), TD, 80, 365, 30000, True),           # waiting time of 10 years after the last dose
        (9, 1, (None,), FLU, 90, 177, 30000, True),             # flu, one dose
        (10, 2, (60, None), MEN, 100, 57, 730, True),           # primary series
        (11, 1, (None,), MEN, 100, 365, 30000, True),           # its booster: one dose, same product and disease
        (12, 1, (None,), FLU, 91, 1095, 30000, True),           # flu for older children
    ):
        for k in range(1, n + 1):
            rows.append({"regimen_id": rid, "dose_no": k, "n_doses": n, "product_id": prod,
                         "disease_list": dis, "interval_days": intervals[k - 1], "min_age_days": lo,
                         "max_age_days": hi})
    return pd.DataFrame(rows).astype({"interval_days": "Int64", "product_id": "Int64"})


def customers(*specs) -> pd.DataFrame:
    return pd.DataFrame([{"customer_id": cid, "birth_date": T(b), "first_package_date": pd.NaT,
                          "first_single_date": T("2023-01-01"), "sample_weight": 2.0} for cid, b in specs])


def dose(cid, pr, rid, k, completed=None, created=None, source="internal", **extra) -> dict:
    completed = T(completed) if completed else pd.NaT
    created = T(created) if created else completed + pd.Timedelta(hours=9)
    return {"dose_id": f"{pr}-{k}", "customer_id": cid, "patient_regimen_id": pr, "regimen_id": rid,
            "dose_no": k, "vaccine_id": rid * 10, "source": source, "completed_on": completed,
            "schedule_created_at": created, **extra}


def run(rows, cust, origin=ORIGIN):
    d = pd.DataFrame(rows)
    return dd.candidate_doses(d, regimen_table(), cust, origin)


def _anchor(cid, step_date, ref=None, planned=None):
    return pd.DataFrame([{"anchor_id": cid, "customer_id": cid, "step_date": T(step_date),
                          "real_data_cutoff_date": T(planned or step_date), "spell_start_date": T(ref or step_date)}])


def at(rows, cid, birth, step_date, horizon=0, reg=None):
    """Candidates of one customer at one date, indexed by disease."""
    out = dd.candidates_at(pd.DataFrame(rows), reg if reg is not None else regimen_table(), customers((cid, birth)),
                           _anchor(cid, step_date), c_horizon_days=horizon)
    return out.set_index("disease")


# --- the candidate rules ---------------------------------------------------------------------

ALL_DISEASES = {"A", "B", "C", HEPB, TD, FLU, MEN}


def test_next_dose_due_date_and_overdue():
    cust = customers(("k1", "2025-06-01"))
    out = run([dose("k1", "p1", 1, 1, "2025-09-01")], cust)
    a = out[out.disease == "A"].iloc[0]
    assert (a.regimen_id, a.dose_no, a.due_date, a.candidate_kind) == (1, 2, T("2025-10-01"), "series_in_progress")
    assert a.days_overdue == 30 and not a.has_open_planned_dose and a.reference_dose_id == "p1#2"
    assert a.candidate_id == "k1#A" and a.n_doses_received == 1 and a.days_since_last_dose == 60
    assert not a.is_completed_regimen


def test_every_launched_disease_is_a_candidate_and_no_rule_removes_one():
    # A is started, and the customer is a baby: every other disease with a regimen is still a candidate
    c = at([dose("k1", "p1", 1, 1, "2025-09-01")], "k1", "2025-07-01", "2025-10-31")
    assert set(c.index) == ALL_DISEASES and c.index.is_unique
    assert c.loc["A", "candidate_kind"] == "series_in_progress" and c.loc["A", "regimen_id"] == 1
    assert c.loc["B", "candidate_kind"] == "new_disease" and c.loc["B", "n_doses_received"] == 0
    # a customer far outside every age range (born 1930) still has all of them
    old = at([dose("k1", "p1", 1, 1, "2025-09-01")], "k1", "1930-01-01", "2025-10-31")
    assert set(old.index) == ALL_DISEASES


def test_a_completed_hepatitis_b_series_is_still_a_candidate_with_the_completed_feature():
    rows = [dose("k1", "p1", 6, 1, "2000-02-01"), dose("k1", "p1", 6, 2, "2000-03-01"), dose("k1", "p1", 6, 3, "2000-05-01")]
    c = at(rows, "k1", "2000-01-01", "2025-10-31")
    h = c.loc[HEPB]
    assert h.is_completed_regimen and h.candidate_kind == "no_series_open" and h.n_doses_received == 3
    assert h.days_since_last_dose == (T("2025-10-31") - T("2000-05-01")).days and pd.isna(h.due_date)


def test_td_waiting_time_end_date_is_the_last_dose_plus_the_waiting_time():
    rows = [dose("k1", "p1", 8, 1, "2015-02-01"), dose("k1", "p1", 8, 2, "2015-03-01")]
    c = at(rows, "k1", "1985-01-01", "2025-10-31")
    row = c.loc[TD]
    assert row.is_completed_regimen and row.has_waiting_time_regimen
    assert row.waiting_time_end_date == T("2015-03-01") + pd.Timedelta(days=3650)  # 2025-02-26
    assert not c.loc[HEPB, "has_waiting_time_regimen"] and pd.isna(c.loc[HEPB, "waiting_time_end_date"])


def test_flu_after_a_dose_has_no_due_date_but_keeps_the_history_features():
    rows = [dose("k1", "p1", 9, 1, "2024-09-30")]
    c = at(rows, "k1", "1990-01-01", "2025-10-31")
    f = c.loc[FLU]
    assert f.candidate_kind == "no_series_open" and f.is_completed_regimen and pd.isna(f.due_date)
    assert f.days_since_last_dose == (T("2025-10-31") - T("2024-09-30")).days


def test_a_disease_not_yet_launched_is_not_a_candidate_and_is_added_from_its_launch_month():
    reg = regimen_table().assign(launch_date=pd.NaT)
    reg.loc[reg.regimen_id == 2, "launch_date"] = T("2025-12-01")
    c = at([dose("k1", "p0", 1, 1, "2025-09-01")], "k1", "2024-06-01", "2025-10-31", reg=reg)
    assert "B" not in c.index and len(c) == len(ALL_DISEASES) - 1
    c2 = at([dose("k1", "p0", 1, 1, "2025-09-01")], "k1", "2024-06-01", "2025-12-05", reg=reg)
    assert "B" in c2.index


def test_the_due_date_of_a_new_disease_is_the_youngest_minimum_age():
    c = at([dose("k1", "p0", 1, 1, "2025-09-01")], "k1", "2024-06-01", "2025-10-31")
    assert c.loc["B", "due_date"] == T("2024-06-01") + pd.Timedelta(days=365)
    assert c.loc[FLU, "due_date"] == T("2024-06-01") + pd.Timedelta(days=177)  # youngest minimum age of the flu regimens
    assert pd.isna(at([dose("k1", "p1", 6, 1, "2024-07-01"), dose("k1", "p1", 6, 2, "2024-08-01"),
                       dose("k1", "p1", 6, 3, "2024-10-01")], "k1", "2024-06-01", "2025-10-31").loc[HEPB, "due_date"])


def test_a_skipped_due_dose_stays_a_candidate():
    c = at([dose("k1", "p1", 1, 1, "2024-01-01")], "k1", "2023-12-01", "2025-10-31")
    row = c.loc["A"]
    assert row.candidate_kind == "series_in_progress" and row.due_date == T("2024-01-31")
    assert (T("2025-10-31") - row.due_date).days > 365


def test_a_regimen_is_in_use_from_its_first_use_date_until_its_last_use_date():
    """In use on day d when first_use <= d and last_use > d; from last_use on it has stopped."""
    reg = regimen_table().assign(regimen_first_use_date=pd.NaT, regimen_last_use_date=pd.NaT)
    reg.loc[reg.regimen_id == 5, ["regimen_first_use_date", "regimen_last_use_date"]] = [T("2025-03-01"), T("2025-09-01")]
    rows = [dose("k1", "p1", 1, 1, "2024-01-15")]
    assert "C" not in at(rows, "k1", "2024-01-01", "2025-02-28", reg=reg).index  # not yet in use
    assert "C" in at(rows, "k1", "2024-01-01", "2025-03-01", reg=reg).index  # first use day: in use
    assert "C" in at(rows, "k1", "2024-01-01", "2025-08-31", reg=reg).index
    assert "C" not in at(rows, "k1", "2024-01-01", "2025-09-01", reg=reg).index  # last use day: stopped from that day


def test_age_features_use_max_age_days_as_they_are():
    old = at([dose("old", "p1", 1, 1, "2024-06-01")], "old", "2019-01-01", "2025-10-31")
    assert old.loc["A", "is_older_than_every_max_age"] and not old.loc["A", "is_within_launched_age_range"]
    assert old.loc["A", "candidate_kind"] == "series_in_progress"  # still a candidate: no rule removes it
    baby = at([dose("baby", "p2", 1, 1, "2025-09-01")], "baby", "2025-07-01", "2025-10-31")
    assert baby.loc["A", "is_within_launched_age_range"] and not baby.loc["B", "is_within_launched_age_range"]
    assert not baby.loc["B", "is_older_than_every_max_age"]


def test_reference_dose_is_the_regimen_whose_age_range_holds_the_customer():
    c = at([dose("k1", "p0", 2, 1, "2025-09-01")], "k1", "2022-07-01", "2025-10-31")  # about 1,218 days old
    assert c.loc[FLU, "regimen_id"] == 12
    c2 = at([dose("k1", "p0", 2, 1, "2025-09-01")], "k1", "2024-07-01", "2025-10-31")  # about 487 days old
    assert c2.loc[FLU, "regimen_id"] == 9
    c3 = at([dose("k1", "p0", 2, 1, "2025-09-01")], "k1", "2025-09-01", "2025-10-31")  # too young for both
    assert c3.loc[FLU, "regimen_id"] == 9  # the regimen with the smallest minimum age


def test_external_dose_entered_after_origin_is_ignored():
    cust = customers(("k1", "2025-03-01"))
    late = [dose("k1", "p1", 1, 1, "2025-06-01"),
            dose("k1", "p1", 1, 2, "2025-07-05", created="2025-11-10", source="external")]
    a = run(late, cust).query("disease == 'A'").iloc[0]
    assert a.dose_no == 2 and a.due_date == T("2025-07-01") and a.n_doses_received == 1
    known = [dose("k1", "p1", 1, 1, "2025-06-01"),
             dose("k1", "p1", 1, 2, "2025-07-05", created="2025-10-20", source="external")]
    a = run(known, cust).query("disease == 'A'").iloc[0]
    assert a.dose_no == 3 and a.due_date == T("2025-07-05") + pd.Timedelta(days=60) and a.n_doses_received == 2


def test_dose_given_before_its_due_date():
    cust = customers(("k1", "2025-03-01"))
    rows = [dose("k1", "p1", 1, 1, "2025-08-26"), dose("k1", "p1", 1, 2, "2025-09-20")]  # due 2025-09-25
    a = run(rows, cust).query("disease == 'A'").iloc[0]
    assert a.dose_no == 3 and a.due_date == T("2025-09-20") + pd.Timedelta(days=60)
    pairs = dd.delay_pairs(pd.DataFrame(rows), regimen_table(), cust, ORIGIN)
    pair = pairs[pairs.dose_no == 2].iloc[0]
    assert pair.event and pair.time == -5


def test_schedule_row_flag_uses_creation_date_only():
    cust = customers(("k1", "2025-03-01"))
    before = [dose("k1", "p1", 1, 1, "2025-09-01"), dose("k1", "p1", 1, 2, None, created="2025-09-01 10:00")]
    after = [dose("k1", "p1", 1, 1, "2025-09-01"), dose("k1", "p1", 1, 2, None, created="2025-11-02 10:00")]
    a = run(before, cust).query("disease == 'A'").iloc[0]
    assert a.has_open_planned_dose == 1 and a.open_planned_dose_age_days == (T("2025-10-31") - T("2025-09-01")).days
    assert run(after, cust).query("disease == 'A'").has_open_planned_dose.iloc[0] == 0


def test_only_tracked_customers():
    cust = customers(("gone", "2020-01-01"), ("here", "2024-01-01"))
    rows = [dose("gone", "p1", 1, 1, "2022-03-01"), dose("here", "p2", 1, 1, "2025-01-10")]
    assert set(run(rows, cust).customer_id) == {"here"}


def test_never_reads_undated_fields():
    cust = customers(("k1", "2025-06-01"))
    rows = [dose("k1", "p1", 1, 1, "2025-09-01", expected_date=T("2025-12-31"), status="cancelled",
                 schedule_updated_at=T("2026-01-01"), package_planned_date=T("2026-02-01"))]
    with_fields = run(rows, cust)
    without = run([{k: v for k, v in rows[0].items() if k in dd.DOSE_COLUMNS}], cust)
    pd.testing.assert_frame_equal(with_fields, without)


# --- Leakage on the synthetic data ---------------------------------------------------------


def perturb_after(dose_history: pd.DataFrame, customer: pd.DataFrame, origin: pd.Timestamp, seed=1):
    """Change everything that is not known at the end of ``origin``."""
    rng = np.random.default_rng(seed)
    end = origin + pd.Timedelta(days=1)
    d = dose_history.copy()
    n = len(d)
    # Undated, overwritten fields: anything.
    d["expected_date"] = d.expected_date.sample(frac=1, random_state=seed).to_numpy()
    d["status"] = rng.choice(["open", "closed", "cancelled", "completed"], n)
    d["schedule_updated_at"] = pd.Timestamp("2027-01-01")
    d["package_planned_date"] = pd.Timestamp("2026-06-01")
    # Rows created after the origin: drop half, move the rest.
    created_after = d.schedule_created_at >= end
    drop = created_after & (rng.random(n) < 0.5)
    d = d[~drop]
    late = d.completed_on >= end
    d.loc[late, "completed_on"] = d.loc[late, "completed_on"] + pd.Timedelta(days=17)
    # Rows created before the origin but given after it: some never given after all.
    pre_open = (d.schedule_created_at < end) & d.completed_on.notna() & (d.completed_on >= end)
    d.loc[pre_open & (rng.random(len(d)) < 0.5), "completed_on"] = pd.NaT
    # A new regimen started after the origin by an existing customer.
    extra = d.iloc[[0]].assign(dose_id="NEW", patient_regimen_id="NEW-PR", completed_on=end + pd.Timedelta(days=3),
                               schedule_created_at=end + pd.Timedelta(days=3, hours=9), source="internal")
    d = pd.concat([d, extra], ignore_index=True)
    c = customer.copy()
    after = c.first_package_date >= end
    c.loc[after, "first_package_date"] = c.loc[after, "first_package_date"] + pd.Timedelta(days=40)
    return d, c


@pytest.mark.parametrize("origin", [pd.Timestamp("2025-10-31"), pd.Timestamp("2024-10-31")])
def test_no_leakage_after_origin(synthetic, origin):
    d, reg, cust = synthetic["dose_history"], synthetic["regimen"], synthetic["customer"]
    d2, cust2 = perturb_after(d, cust, origin)
    pd.testing.assert_frame_equal(dd.candidate_doses(d, reg, cust, origin), dd.candidate_doses(d2, reg, cust2, origin))
    s1, b1 = dd.delay_distribution(d, reg, cust, origin)
    s2, b2 = dd.delay_distribution(d2, reg, cust2, origin)
    pd.testing.assert_frame_equal(s1, s2)
    pd.testing.assert_frame_equal(b1, b2)


def test_perturbation_really_changes_the_future(synthetic):
    """Guard for the leakage test: the same perturbation does change results at a later origin."""
    d, reg, cust = synthetic["dose_history"], synthetic["regimen"], synthetic["customer"]
    d2, cust2 = perturb_after(d, cust, pd.Timestamp("2024-10-31"))
    later = pd.Timestamp("2025-10-31")
    assert not dd.candidate_doses(d, reg, cust, later).equals(dd.candidate_doses(d2, reg, cust2, later))


# --- Delay distribution --------------------------------------------------------------------


def test_delay_distribution_sums_and_fallback(synthetic):
    d, reg, cust = synthetic["dose_history"], synthetic["regimen"], synthetic["customer"]
    summary, bins = dd.delay_distribution(d, reg, cust, ORIGIN)
    total = bins.groupby("group").prob.sum()
    assert summary.group.is_unique and set(total.index) == set(summary.group)
    assert np.allclose((total + summary.set_index("group").p_never.reindex(total.index)).to_numpy(), 1.0)
    assert (summary.loc[summary.level != "overall", "n_pairs"] >= dd.MIN_PAIRS).all()
    assert (summary.p_never.between(0, 1)).all()
    # Every type (b) candidate gets a group; small groups fall back.
    cand = dd.attach_delay_group(dd.candidate_doses(d, reg, cust, ORIGIN), summary)
    assert cand.loc[cand.candidate_kind == "series_in_progress", "p_never"].notna().all()
    coarse, _ = dd.delay_distribution(d, reg, cust, ORIGIN, min_pairs=10**9)
    assert set(coarse.level) == {"overall"}
    assert set(dd.attach_delay_group(cand, coarse).query("candidate_kind == 'series_in_progress'").delay_level) == {"overall"}


def test_delay_pairs_respect_observation_entry(synthetic):
    d, reg, cust = synthetic["dose_history"], synthetic["regimen"], synthetic["customer"]
    p = dd.delay_pairs(d, reg, cust, ORIGIN)
    entry = p.customer_id.map(dd.entry_dates(d, ORIGIN))
    assert ((p.start >= (entry - p.due_date).dt.days) | (p.start == -dd.EARLY_LIMIT_DAYS)).all()
    assert (p.start <= p.time).all() and (p.due_date <= ORIGIN).all()
    assert (p.time < 0).any()  # some doses come before their due date



# --- candidates_at, CustomerState and update_candidates (clauses 3.4, 3.5) -------------------------


def test_candidates_at_planned_dose_uses_cutoff_and_unknown_interval_gives_empty_due():
    cust = customers(("k1", "2025-06-01"))
    reg = regimen_table()
    reg.loc[(reg.regimen_id == 1) & (reg.dose_no == 1), "interval_days"] = pd.NA
    rows = [dose("k1", "p1", 1, 1, "2025-08-01"), dose("k1", "p1", 1, 2, None, created="2025-08-20")]
    out = dd.candidates_at(pd.DataFrame(rows), reg, cust, _anchor("k1", "2025-08-01", planned="2025-08-01"))
    a = out[out.disease == "A"].iloc[0]
    assert pd.isna(a.due_date) and pd.isna(a.days_until_due_date) and bool(a.is_interval_missing) and a.has_open_planned_dose == 0
    out2 = dd.candidates_at(pd.DataFrame(rows), reg, cust, _anchor("k1", "2025-08-01", planned="2025-08-31"))
    assert out2[out2.disease == "A"].has_open_planned_dose.iloc[0] == 1


def test_candidates_at_external_dose_known_only_once_entered():
    cust = customers(("k1", "2025-06-01"))
    rows = [dose("k1", "p1", 1, 1, "2025-08-01", created="2025-09-15", source="external")]
    before = dd.candidates_at(pd.DataFrame(rows), regimen_table(), cust, _anchor("k1", "2025-09-01"))
    after = dd.candidates_at(pd.DataFrame(rows), regimen_table(), cust, _anchor("k1", "2025-09-20"))
    assert "p1#2" not in set(before.reference_dose_id) and "p1#2" in set(after.reference_dose_id)


def _state(rows, step_date="2025-09-01", birth="2025-06-01", last="2025-09-01", horizon=730):
    d = pd.DataFrame(rows)
    cust = customers(("k1", birth))
    cands = dd.candidates_at(d, regimen_table(), cust, _anchor("k1", step_date), c_horizon_days=horizon)
    known = dd.known_given(d, T(step_date)).assign(due_date=pd.NaT)[list(dd.STATE_DOSE_COLUMNS)]
    visits = pd.DataFrame([{"customer_id": "k1", "visit_date": T(last), "visit_index": 1, "source": "provider",
                            "vaccine_ids": [10], "diseases": ["A"], "n_doses": 1, "days_since_previous_visit": pd.NA,
                            "entered_in_system_date": T(last), "is_entered_before_origin": True}])
    cols = [*dd.CANDIDATE_COLUMNS, *dd.STATE_CANDIDATE_EXTRA]
    return dd.CustomerState("k1", T(step_date), T(birth), {}, visits, T(last), 0, cands[cols].reset_index(drop=True),
                            frozenset({1}), frozenset({"A"}), known.reset_index(drop=True))


def test_update_candidates_next_dose_and_visit_row():
    st = _state([dose("k1", "p1", 1, 1, "2025-09-01")])
    assert st.candidates.set_index("disease").loc["A", "reference_dose_id"] == "p1#2"
    new = dd.update_candidates(st, "2025-10-05", ["k1#A"], regimen_table())
    a = new.candidates.set_index("disease").loc["A"]
    assert a.reference_dose_id == "p1#3" and a.due_date == T("2025-12-04") and a.days_until_due_date == 60
    assert a.has_open_planned_dose == 0 and new.step_date == T("2025-10-05") and new.days_waited == 0
    assert new.last_provider_visit == T("2025-10-05")
    assert len(new.visits) == 2 and new.visits.iloc[-1].days_since_previous_visit == 34 and new.visits.iloc[-1].n_doses == 1
    assert len(st.visits) == 1  # pure: the old state is unchanged


def test_update_candidates_matches_a_rebuild_from_all_doses():
    rows = [dose("k1", "p1", 1, 1, "2025-09-01")]
    st = _state(rows)
    new = dd.update_candidates(st, "2025-10-05", ["k1#A"], regimen_table())
    rows2 = rows + [dose("k1", "p1", 1, 2, "2025-10-05")]
    again = dd.candidates_at(pd.DataFrame(rows2), regimen_table(), customers(("k1", "2025-06-01")),
                             _anchor("k1", "2025-10-05"))
    cols = ["candidate_id", "disease", "regimen_id", "dose_no", "product_id", "candidate_kind", "due_date", "reference_dose_id"]
    pd.testing.assert_frame_equal(new.candidates[cols].sort_values("disease").reset_index(drop=True),
                                  again[cols].sort_values("disease").reset_index(drop=True))


def test_update_candidates_new_disease_starts_a_series_and_one_dose_is_counted_once():
    st = _state([dose("k1", "p0", 2, 1, "2025-09-01")], birth="2024-06-01")
    ids = set(st.candidates.candidate_id)
    assert "k1#A" in ids and st.candidates.set_index("disease").loc["A", "candidate_kind"] == "new_disease"
    new = dd.update_candidates(st, "2025-09-20", ["k1#A"], regimen_table())
    a = new.candidates.set_index("disease").loc["A"]
    assert a.candidate_kind == "series_in_progress" and a.dose_no == 2
    assert a.reference_dose_id == "k1#sim#1#20250920#2" and 1 in new.started_regimen_ids
    # two diseases of one regimen dose given together are one dose
    reg = regimen_table()
    reg.loc[reg.regimen_id == 1, "disease_list"] = "A | A2"
    st2 = _state([dose("k1", "p0", 2, 1, "2025-09-01")], birth="2024-06-01")
    cands = dd.candidates_at(pd.DataFrame([dose("k1", "p0", 2, 1, "2025-09-01")]), reg, customers(("k1", "2024-06-01")),
                             _anchor("k1", "2025-09-01"), c_horizon_days=730)
    st2 = dd.CustomerState(**{**st2.__dict__, "candidates": cands[[*dd.CANDIDATE_COLUMNS, *dd.STATE_CANDIDATE_EXTRA]]})
    new2 = dd.update_candidates(st2, "2025-09-20", ["k1#A", "k1#A2"], reg)
    assert new2.visits.iloc[-1].n_doses == 1


def test_update_candidates_giving_flu_keeps_it_a_candidate_with_the_history_features():
    st = _state([dose("k1", "p0", 2, 1, "2025-09-01")], birth="2000-01-01")
    assert st.candidates.set_index("disease").loc[FLU, "candidate_kind"] == "new_disease"
    new = dd.update_candidates(st, "2025-10-01", [f"k1#{FLU}"], regimen_table())
    f = new.candidates.set_index("disease").loc[FLU]
    assert f.candidate_kind == "no_series_open" and f.is_completed_regimen and f.n_doses_received == 1
    assert f.days_since_last_dose == 0 and len(new.candidates) == len(st.candidates)  # no disease left the list


def test_update_candidates_unknown_interval_keeps_empty_due():
    reg = regimen_table()
    reg.loc[(reg.regimen_id == 1) & (reg.dose_no == 2), "interval_days"] = pd.NA
    st = _state([dose("k1", "p1", 1, 1, "2025-09-01")])
    new = dd.update_candidates(st, "2025-10-05", ["k1#A"], reg)
    a = new.candidates.set_index("disease").loc["A"]
    assert pd.isna(a.due_date) and pd.isna(a.days_until_due_date) and bool(a.is_interval_missing)


def test_update_candidates_external_keeps_spell_open_and_errors():
    st = _state([dose("k1", "p1", 1, 1, "2025-09-01")])
    new = dd.update_candidates(st, "2025-10-05", ["k1#A"], regimen_table(), source="external")
    assert new.last_provider_visit == T("2025-09-01") and new.days_waited == 34
    assert new.candidates.set_index("disease").loc["A", "days_until_due_date"] == 94
    with pytest.raises(ValueError):
        dd.update_candidates(st, "2025-10-05", ["nope"], regimen_table())
    with pytest.raises(ValueError):
        dd.update_candidates(st, "2025-08-01", [], regimen_table())


def test_update_candidates_keeps_a_disease_past_its_maximum_age_with_the_feature():
    st = _state([dose("k1", "p1", 1, 1, "2025-09-01")])
    new = dd.update_candidates(st, T("2025-06-01") + pd.Timedelta(days=2001), [], regimen_table())
    a = new.candidates.set_index("disease").loc["A"]
    assert a.is_older_than_every_max_age and len(new.candidates) == len(st.candidates)


def test_a_baby_not_yet_old_enough_has_every_disease_with_its_future_due_date():
    cust = customers(("k1", "2025-09-01"))  # 30 days old at the anchor; regimen 1 starts at 42 days
    rows = [dose("k1", "p0", 2, 1, None, created="2025-09-30")]  # a schedule row only, nothing given
    out = dd.candidates_at(pd.DataFrame(rows), regimen_table(), cust, _anchor("k1", "2025-10-01"))
    assert set(out.disease) == ALL_DISEASES
    row = out[out.disease == "A"].iloc[0]
    assert row.due_date == T("2025-10-13") and row.days_until_due_date == 12 and not row.is_within_launched_age_range


@pytest.mark.parametrize("fn", [dd.candidate_doses, dd.delay_pairs, dd.delay_distribution])
def test_origin_is_a_required_argument(fn):
    cust = customers(("k1", "2025-06-01"))
    with pytest.raises(TypeError):
        fn(pd.DataFrame([dose("k1", "p1", 1, 1, "2025-09-01")]), regimen_table(), cust)


def test_a_planned_dose_row_carries_no_due_date_and_counts_the_days_from_its_creation():
    # a schedule row for dose 1 of regimen 2 (disease B), created 2025-08-01, never given; the customer is 800 days old
    rows = [dose("k1", "p0", 2, 1, None, created="2025-08-01 10:00", expected_date=T("2025-11-15"),
                 package_planned_date=T("2025-11-20"))]
    c = at(rows, "k1", "2023-08-10", "2025-10-31")
    b = c.loc["B"]
    assert b.has_open_planned_dose == 1 and b.open_planned_dose_age_days == (T("2025-10-31") - T("2025-08-01")).days
    assert b.due_date == T("2023-08-10") + pd.Timedelta(days=365)  # dose 1 at the minimum age, not the date of a planned-dose row
    assert c.loc["A", "has_open_planned_dose"] == 0 and pd.isna(c.loc["A", "open_planned_dose_age_days"])
    # a schedule row created after the prediction date is not an open planned-dose row yet
    later = at([dose("k1", "p0", 2, 1, None, created="2025-11-02 10:00")], "k1", "2023-08-10", "2025-10-31")
    assert later.loc["B", "has_open_planned_dose"] == 0


def test_update_candidates_keeps_the_planned_dose_row_and_counts_the_days_from_its_creation():
    rows = [dose("k1", "p0", 2, 1, None, created="2025-08-01 10:00")]
    st = _state(rows, step_date="2025-09-01", birth="2023-08-10")
    new = dd.update_candidates(st, "2025-10-05", [], regimen_table())
    b = new.candidates.set_index("disease").loc["B"]
    assert b.has_open_planned_dose == 1 and b.open_planned_dose_age_days == (T("2025-10-05") - T("2025-08-01")).days
    given = dd.update_candidates(st, "2025-10-05", ["k1#B"], regimen_table()).candidates.set_index("disease").loc["B"]
    assert given.has_open_planned_dose == 0 and pd.isna(given.open_planned_dose_age_days)  # the planned dose was given


def test_the_newest_open_planned_dose_row_gives_the_21_days_example():
    # two open rows of hepatitis-like disease A: dose 4 created 2021-01-05 (never closed) and a new row created on 2025-10-10
    rows = [dose("k1", "p1", 1, 1, "2025-09-01"),
            dose("k1", "p1", 1, 2, None, created="2021-01-05 10:00"),
            dose("k1", "p2", 4, 1, None, created="2025-10-10 09:00")]
    c = at(rows, "k1", "2025-03-01", "2025-10-31")
    a = c.loc["A"]
    assert a.has_open_planned_dose == 1 and a.open_planned_dose_age_days == 21  # 2025-10-31 minus 2025-10-10, not 1,760
    assert dd.newest_planned_dose_created_date(dd.open_planned_dose_rows(
        pd.DataFrame(rows).assign(step_date=T("2025-10-31"), real_data_cutoff_date=T("2025-10-31"))), ["customer_id"]).iloc[0] == T("2025-10-10")


def test_update_candidates_keeps_the_newest_planned_dose_row():
    rows = [dose("k1", "p0", 2, 1, None, created="2025-08-01 10:00"), dose("k1", "p9", 2, 1, None, created="2025-09-20 10:00")]
    st = _state(rows, step_date="2025-10-01", birth="2023-08-10")
    assert st.candidates.set_index("disease").loc["B", "open_planned_dose_age_days"] == 11
    new = dd.update_candidates(st, "2025-10-15", [], regimen_table())
    assert new.candidates.set_index("disease").loc["B", "open_planned_dose_age_days"] == 25  # counted from 2025-09-20


def test_day_counts_are_counted_up_to_the_prediction_date_30_days_example():
    # last dose on 2025-10-01, prediction date 2025-10-31, spell started earlier on 2025-09-15
    rows = [dose("k1", "p1", 1, 1, "2025-10-01"), dose("k1", "p2", 4, 1, None, created="2025-10-10 09:00")]
    out = dd.candidates_at(pd.DataFrame(rows), regimen_table(), customers(("k1", "2025-03-01")),
                           _anchor("k1", "2025-10-31", ref="2025-09-15"))
    a = out.set_index("disease").loc["A"]
    assert a.days_since_last_dose == 30  # 2025-10-31 minus 2025-10-01, not 0
    assert a.open_planned_dose_age_days == 21  # 2025-10-31 minus 2025-10-10
    assert a.days_until_due_date == (T("2025-10-31") - T("2025-09-15")).days + (a.due_date - T("2025-10-31")).days  # counted from the spell start
    # a later chain step: giving the dose on 2025-11-20 resets the count
    st = _state(rows, step_date="2025-10-31", birth="2025-03-01", last="2025-09-15")
    new = dd.update_candidates(st, "2025-11-20", ["k1#A"], regimen_table())
    assert new.candidates.set_index("disease").loc["A", "days_since_last_dose"] == 0
    kept = new.candidates.set_index("disease").loc["B", "days_since_last_dose"]
    assert pd.isna(kept)
