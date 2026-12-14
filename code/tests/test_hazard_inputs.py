"""Tests of the hazard model inputs (hazard_inputs.py). Stub tables stand in for the shared inputs of part 3."""

import numpy as np
import pandas as pd
import pytest

from schedpred import config
from schedpred import hazard_inputs as ph

T = pd.Timestamp
CUT = T("2025-10-31")  # the forecast origin used as the cut-off in the tests


def make_stub(n: int = 400, seed: int = 0) -> dict:
    """Small stub of the shared inputs: customer, visits, spells (train only) and candidates.

    Each spell has a next dose A of a series in progress (two disease rows, due on day D, booked) and a far dose B (due day 400).
    The visit happens about day D with 85% probability; otherwise the spell is censored on day 200.
    """
    rng = np.random.default_rng(seed)
    ids = [f"c{i:04d}" for i in range(n)]
    start = T("2024-01-01") + pd.to_timedelta(rng.integers(0, 400, n), unit="D")
    due = rng.integers(20, 60, n)
    has_event = rng.random(n) < 0.85
    visit_day = np.maximum(1, np.round(due + rng.normal(0, 4, n))).astype(int)
    duration = np.where(has_event, visit_day, 200)
    customer = pd.DataFrame({
        "customer_id": ids, "birth_date": start - pd.to_timedelta(rng.integers(100, 1500, n), unit="D"),
        "sex": rng.choice(["M", "F"], n), "first_visit_date": start - pd.Timedelta(days=60), "sample_weight": 2.0})
    spells = pd.DataFrame({
        "customer_id": ids, "spell_id": [f"{c}#{s:%Y%m%d}#train" for c, s in zip(ids, start)], "start_date": start,
        "end_date": start + pd.to_timedelta(duration, unit="D"), "duration_days": duration, "event": has_event.astype(int),
        "split": "train", "days_waited_at_origin": np.nan, "days_before_training_start": 0, "sample_weight": 2.0})
    visit_rows = []
    for i, cid in enumerate(ids):
        visit_rows.append((cid, start[i] - pd.Timedelta(days=30), 1, "provider", 1, np.nan))
        visit_rows.append((cid, start[i], 2, "provider", 1 + (i % 4 == 0) * 2, 30))
    visits = pd.DataFrame(visit_rows, columns=["customer_id", "visit_date", "visit_index", "source", "n_doses", "days_since_previous_visit"])
    visits["is_entered_before_origin"] = True
    cand_rows = []
    for i, sid in enumerate(spells["spell_id"]):
        given = int(has_event[i] and rng.random() < 0.9)
        for disease in ("d1", "d2"):
            cand_rows.append((sid, "A", disease, 1, 2, "series_in_progress", 1, due[i], given, False, 19))
        cand_rows.append((sid, "B", "d3", 2, 1, "new_disease", 0, 400, 0, False, pd.NA))
    cand = pd.DataFrame(cand_rows, columns=["spell_id", "candidate_id", "disease", "regimen_id", "dose_no", "candidate_kind",
                                            "has_open_planned_dose", "days_until_due_date", "is_given_at_next_visit", "is_interval_missing", "open_planned_dose_age_days"])
    cand["due_date"] = pd.NaT
    return {"customer": customer, "visits": visits, "spells": spells, "candidates": cand}


def one_spell(duration: int, event: int, days_before_training_start: int = 0, start: str = "2024-03-01", split: str = "train") -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": ["k1"], "spell_id": [f"k1#{start}#{split}"], "start_date": [T(start)],
        "end_date": [T(start) + pd.Timedelta(days=duration)], "duration_days": [duration], "event": [event],
        "split": [split], "days_waited_at_origin": [np.nan], "days_before_training_start": [days_before_training_start], "sample_weight": [2.0]})


def no_candidates() -> pd.DataFrame:
    return pd.DataFrame(columns=["spell_id", "candidate_id", "disease", "regimen_id", "dose_no", "candidate_kind",
                                 "has_open_planned_dose", "days_until_due_date", "is_given_at_next_visit", "is_interval_missing", "open_planned_dose_age_days"])


def plain_features(spells: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"spell_id": spells["spell_id"], "customer_id": spells["customer_id"], "start_date": spells["start_date"],
                         "sex": "F", "age_at_spell_start_months": 12.0, "age_at_first_visit_months": 6.0, "has_no_history": 0,
                         **{c: 0.0 for c in ph.HISTORY_COLUMNS}, "past_switch_count": 0.0, "mean_past_delay_days": 0.0, "is_past_delay_missing": 1.0})


# ---- calendar ---------------------------------------------------------------------------
def test_hazard_calendar_features_of_dates_tet_and_holidays():
    cal = ph.hazard_calendar_features_of_dates(pd.DatetimeIndex(["2025-01-27", "2025-01-29", "2025-03-15", "2026-02-16"]))
    assert cal["days_after_tet"].tolist()[:2] == [-2.0, 0.0]
    assert cal["is_tet_holiday"].tolist() == [1, 1, 0, 1]
    assert cal["is_public_holiday"].tolist() == [0, 0, 0, 0]
    assert ph.hazard_calendar_features_of_dates(pd.DatetimeIndex(["2025-04-30"]))["is_public_holiday"].iloc[0] == 1
    assert cal["day_of_week"].iloc[0] == 0  # 2025-01-27 is a Monday


def test_compare_with_calendar_week_lists_a_mismatch_and_changes_nothing():
    # the week of 2024-02-12 lists 12, 13 and 14 February (3 days), as the official file does; a quiet week matches too
    same = pd.DataFrame({"week_start": [T("2024-02-12"), T("2024-03-11")], "tet_days_in_week": [3, 0], "holiday_days_in_week": [0, 0]})
    assert ph.compare_with_calendar_week(same).empty
    # the week of 2025-01-27 lists 7 days (the whole break, weekend is_given_at_next_visit); the official file counts 5
    other = pd.DataFrame({"week_start": [T("2025-01-27")], "tet_days_in_week": [5], "holiday_days_in_week": [0]})
    out = ph.compare_with_calendar_week(other)
    assert len(out) == 1 and out["official_tet_days"].iloc[0] == 5 and out["listed_tet_days"].iloc[0] == 7


def test_day_spline_basis():
    basis = ph.day_spline_basis(np.array([10, 731]), knots=(7, 14))
    assert basis["day_linear"].iloc[0] == pytest.approx(0.10)
    assert basis["day_hinge_7"].iloc[0] == pytest.approx(0.03) and basis["day_hinge_14"].iloc[0] == 0.0
    assert basis["day_is_later"].tolist() == [0, 1]
    assert basis["day_linear"].iloc[1] == pytest.approx(7.30)  # day 731 uses the value of day 730


# ---- person-day rows --------------------------------------------------------------------
def test_event_spell_has_label_one_only_on_its_last_day():
    s = one_spell(33, 1)
    out = ph.build_person_days(s, plain_features(s), no_candidates(), cutoff=CUT, no_visit_block_days=1)
    t = out.table
    assert len(t) == 33 and t["day"].tolist() == list(range(1, 34))
    assert t["label"].sum() == 1 and t.loc[t["day"] == 33, "label"].iloc[0] == 1
    assert (t["training_weight"] == 2.0).all()
    assert out.n_full_rows == 33 and out.n_label1 == 1


def test_censored_spell_has_no_label_one():
    s = one_spell(40, 0)
    t = ph.build_person_days(s, plain_features(s), no_candidates(), cutoff=CUT, no_visit_block_days=1).table
    assert len(t) == 40 and t["label"].sum() == 0


def test_week_blocks_example_started_on_a_wednesday_with_a_visit_on_day_100():
    s = one_spell(100, 1, start="2025-03-05")  # Wednesday; day 1 is Thursday 2025-03-06, the visit is Friday 2025-06-13
    t = ph.build_person_days(s, plain_features(s), no_candidates(), cutoff=CUT, no_visit_block_days=7, seed=3).table
    zeros = t[t["label"] == 0]
    assert len(t) == 16 and len(zeros) == 15 and t["label"].sum() == 1
    assert zeros["no_visit_days_weight"].tolist() == [4] + [7] * 13 + [4]
    assert zeros["no_visit_days_weight"].sum() == 99 and (zeros["training_weight"] == 2.0 * zeros["no_visit_days_weight"]).all()
    assert t.loc[t["label"] == 1, "day"].iloc[0] == 100 and t.loc[t["label"] == 1, "training_weight"].iloc[0] == 2.0
    # each kept day lies inside its calendar week: Monday to Sunday blocks, the kept days are in distinct weeks
    dates = pd.to_datetime(s["start_date"].iloc[0]) + pd.to_timedelta(zeros["day"], unit="D")
    assert dates.dt.isocalendar().week.nunique() == 15
    assert zeros["day"].between(1, 99).all()


def test_week_blocks_with_a_visit_on_the_first_day_of_a_block_have_no_no_visit_row():
    s = one_spell(1, 1, start="2025-03-09")  # Sunday; day 1 is Monday 2025-03-10
    t = ph.build_person_days(s, plain_features(s), no_candidates(), cutoff=CUT, no_visit_block_days=7).table
    assert len(t) == 1 and t["label"].iloc[0] == 1


def test_week_blocks_of_a_spell_censored_in_the_middle_of_a_week():
    s = one_spell(7, 0, start="2025-10-24")  # Friday; days 1 to 7 are Saturday 2025-10-25 to Friday 2025-10-31 (the cut-off)
    t = ph.build_person_days(s, plain_features(s), no_candidates(), cutoff=CUT, no_visit_block_days=7).table
    assert t["label"].sum() == 0 and t["no_visit_days_weight"].tolist() == [2, 5]  # Saturday and Sunday; then Monday to Friday


def test_two_week_blocks_and_the_weights_always_add_up_to_the_no_visit_days():
    s = one_spell(100, 1, start="2025-03-05")
    for block in (1, 7, 14):
        t = ph.build_person_days(s, plain_features(s), no_candidates(), cutoff=CUT, no_visit_block_days=block).table
        assert t.loc[t["label"] == 0, "no_visit_days_weight"].sum() == 99
    t14 = ph.build_person_days(s, plain_features(s), no_candidates(), cutoff=CUT, no_visit_block_days=14).table
    assert len(t14) < len(ph.build_person_days(s, plain_features(s), no_candidates(), cutoff=CUT, no_visit_block_days=7).table)


def test_the_draw_is_repeatable_with_the_same_seed_and_changes_with_another_seed():
    stub = make_stub()
    feat = ph.spell_features(stub["spells"], stub["visits"], stub["customer"])
    a = ph.build_person_days(stub["spells"], feat, stub["candidates"], cutoff=CUT, no_visit_block_days=7, seed=3)
    b = ph.build_person_days(stub["spells"], feat, stub["candidates"], cutoff=CUT, no_visit_block_days=7, seed=3)
    c = ph.build_person_days(stub["spells"], feat, stub["candidates"], cutoff=CUT, no_visit_block_days=7, seed=4)
    pd.testing.assert_frame_equal(a.table, b.table)
    assert not (a.table["day"].to_numpy() == c.table["day"].to_numpy()).all()
    assert a.table["label"].sum() == a.n_label1 == int(stub["spells"]["event"].sum())  # every visit day is kept
    zeros = a.table[a.table["label"] == 0]
    assert zeros["training_weight"].sum() / 2.0 == pytest.approx(a.n_label0_full, rel=1e-9)  # the weights stand for every no-visit day
    assert len(a.table) < 0.5 * a.n_full_rows


def test_true_no_visit_days_by_weekday_and_the_weighted_check():
    # no-visit days 1 to 10 of a spell that starts on Wednesday 2025-03-05 (day 1 is Thursday): Thursday to Saturday twice, the rest once
    offset = (T("2025-03-05") - ph.WEEK_ANCHOR).days
    true = ph.true_no_visit_days_by_weekday(np.array([offset]), np.array([1]), np.array([10]))
    assert true.tolist() == [1, 1, 1, 2, 2, 2, 1]  # Monday .. Sunday
    assert ph.true_no_visit_days_by_weekday(np.array([offset]), np.array([5]), np.array([4])).tolist() == [0] * 7  # no no-visit day
    s = one_spell(100, 1, start="2025-03-05")
    out = ph.build_person_days(s, plain_features(s), no_candidates(), cutoff=CUT, no_visit_block_days=7, seed=3)
    check = ph.no_visit_weight_check(out.table, out.true_no_visit_days)
    assert check["true_no_visit_days"].sum() == 99 and check["kept_weight_days"].sum() == 99 and check["kept_rows"].sum() == 15
    assert list(check.columns) == ["weekday", "true_no_visit_days", "kept_rows", "kept_weight_days", "difference_share", "outside_tolerance"]
    # block length 1 keeps every day with weight 1, so the weights equal the true counts exactly
    every = ph.build_person_days(s, plain_features(s), no_candidates(), cutoff=CUT, no_visit_block_days=1)
    assert (ph.no_visit_weight_check(every.table, every.true_no_visit_days)["difference_share"] == 0).all()


def test_the_weighted_check_flags_a_weekday_that_is_more_than_one_percent_off():
    table = pd.DataFrame({"label": 0, "day_of_week": np.arange(7), "no_visit_days_weight": [100, 100, 100, 100, 100, 100, 102]})
    check = ph.no_visit_weight_check(table, np.full(7, 100))
    assert check["outside_tolerance"].tolist() == [False] * 6 + [True]
    assert check["difference_share"].iloc[6] == pytest.approx(0.02)
    ok = ph.no_visit_weight_check(table.assign(no_visit_days_weight=[100, 100, 100, 100, 100, 100, 101]), np.full(7, 100))
    assert not ok["outside_tolerance"].any()  # exactly 1% is within the tolerance


def test_there_is_no_rotation_rule_any_more():
    import inspect
    assert "rule" not in inspect.signature(ph.draw_no_visit_days).parameters
    assert "no_visit_rule" not in inspect.signature(ph.build_person_days).parameters


def test_block_index_starts_on_mondays_and_two_week_blocks_hold_fourteen_days():
    days = np.arange(0, 15)
    assert ph.no_visit_block_index(days, 7).tolist() == [0] * 7 + [1] * 7 + [2]
    assert ph.no_visit_block_index(days, 14).tolist() == [0] * 14 + [1]
    assert ph.WEEK_ANCHOR.day_of_week == 0


def test_spell_longer_than_two_years_has_rows_to_day_730_only():
    s = one_spell(731, 0, start="2023-11-01")
    t = ph.build_person_days(s, plain_features(s), no_candidates(), cutoff=T("2030-01-01"), no_visit_block_days=1).table
    assert ph.DAY_731_ROW is False
    assert t["day"].max() == 730 and len(t) == 730 and t["label"].sum() == 0


def test_entry_day_starts_the_rows_at_entry_day_plus_one():
    s = one_spell(228, 1, days_before_training_start=153, start="2023-06-01")
    t = ph.build_person_days(s, plain_features(s), no_candidates(), cutoff=CUT, no_visit_block_days=1).table
    assert t["day"].min() == 154 and t["day"].max() == 228 and len(t) == 75


def test_no_training_row_after_the_cutoff_and_test_rows_are_not_used():
    cut = T("2025-10-31")
    s = pd.concat([one_spell(100, 1, start="2025-09-01"), one_spell(100, 1, start="2025-09-01", split="test")], ignore_index=True)
    s.loc[1, "customer_id"] = "k2"
    s.loc[1, "spell_id"] = "k2#test"
    t = ph.build_person_days(s, plain_features(s), no_candidates(), cutoff=cut, no_visit_block_days=1).table
    dates = pd.to_datetime(s.loc[0, "start_date"]) + pd.to_timedelta(t["day"], unit="D")
    assert (dates <= cut).all() and t["customer_id"].unique().tolist() == ["k1"]
    assert t["label"].sum() == 0  # the visit lies after the cut-off, so the spell is censored there


# ---- due-date features ------------------------------------------------------------------
def test_due_features_use_only_next_doses_of_a_series_in_progress():
    cand = pd.DataFrame({
        "spell_id": ["s1", "s1", "s1", "s1", "s1", "s2"], "candidate_id": ["A", "B", "C", "D", "E", "A"], "disease": "d",
        "candidate_kind": ["series_in_progress", "series_in_progress", "series_in_progress", "new_disease", "series_in_progress", "series_in_progress"],
        "has_open_planned_dose": [0, 0, 0, 1, 1, 0], "days_until_due_date": [28, 100, np.nan, 31, np.nan, np.nan],
        "is_interval_missing": [False, False, True, False, True, True],
        "open_planned_dose_age_days": pd.array([pd.NA, pd.NA, pd.NA, 10, 19, pd.NA], dtype="Int64")})
    index = ph.DueIndex(pd.Index(["s1", "s2"]), cand)
    f = index.features(np.array([0, 0, 1, 0]), np.array([33, 150, 10, 28]))
    # a dose 1 of a new disease (D, due on day 31) and a booked dose without a due date (E) never count
    assert f["days_after_due_date"].tolist() == [5.0, 50.0, ph.DAYS_AFTER_DUE_DATE_FILL, 0.0]  # day 150: nearest due is 100
    assert f["is_due_date_missing"].tolist() == [0, 0, 1, 0]
    assert f["log_abs_days_after_due_date"].iloc[0] == pytest.approx(np.log(6.0))
    assert f["due_dose_count_within_7_days"].tolist() == [1.0, 0.0, 0.0, 1.0] and f["due_dose_count_within_28_days"].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert index.candidate_count.tolist() == [5, 1] and index.open_planned_dose_row_count.tolist() == [2, 0]
    assert f[ph.DUE_BIN_COLUMNS].sum(axis=1).tolist() == [1, 1, 0, 1]  # one bin per day; none when the due date is missing
    # open planned-dose rows of s1: ages 10 and 19 at the start; the newest is 10 days old and the age grows by one a day; s2 has none
    assert f["customer_has_open_planned_dose"].tolist() == [1, 1, 0, 1]
    assert f["newest_open_planned_dose_age_days"].tolist() == [43.0, 160.0, 0.0, 38.0]
    assert f[ph.LOG_NEWEST_OPEN_PLANNED_DOSE_AGE].iloc[0] == pytest.approx(np.log(44.0)) and f[ph.LOG_NEWEST_OPEN_PLANNED_DOSE_AGE].iloc[2] == 0.0


def test_due_distance_is_cut_to_60_days_and_the_bins_follow_the_limits():
    cand = pd.DataFrame({"spell_id": ["s1"], "candidate_id": ["A"], "disease": "d", "candidate_kind": "series_in_progress",
                         "has_open_planned_dose": 0, "days_until_due_date": [100.0], "is_interval_missing": [False], "open_planned_dose_age_days": [pd.NA]})
    f = ph.DueIndex(pd.Index(["s1"]), cand).features(np.zeros(2, dtype=int), np.array([1, 400]))
    assert f["days_after_due_date"].tolist() == [-60.0, 60.0]  # 99 days before and 300 days after are cut
    bins = ph.due_bins(np.array([-40, -28, -15, -14, -8, -7, -1, 0, 1, 7, 8, 14, 15, 28, 29]))
    assert bins.sum(axis=1).tolist() == [1] * 15
    assert bins.columns.tolist() == ph.DUE_BIN_COLUMNS
    first = {name: i for i, name in enumerate(bins.columns)}
    expected = [0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6, 7, 7, 8]
    assert [int(bins.iloc[i].to_numpy().argmax()) for i in range(15)] == [0] + expected[1:]
    assert ph.due_bins(np.array([5.0]), np.array([True])).to_numpy().sum() == 0


def test_missing_due_date_gives_no_nan_for_the_model():
    s = one_spell(10, 1)
    cand = pd.DataFrame({"spell_id": [s["spell_id"].iloc[0]], "candidate_id": ["A"], "disease": "d", "regimen_id": 1, "dose_no": 2,
                         "candidate_kind": "series_in_progress", "has_open_planned_dose": 1, "days_until_due_date": np.nan, "is_given_at_next_visit": 1, "is_interval_missing": True, "open_planned_dose_age_days": 5})
    t = ph.build_person_days(s, plain_features(s), cand, cutoff=CUT, no_visit_block_days=1).table
    assert not t[["days_after_due_date", "log_abs_days_after_due_date", "due_dose_count_within_7_days"]].isna().any().any()
    pre = ph.date_preprocessor().fit(t)
    assert not np.isnan(pre.transform(t)).any()


# ---- history and the preprocessor -------------------------------------------------------
def test_history_features_example_and_no_leakage():
    v = pd.DataFrame({"customer_id": "k1", "visit_date": [T("2025-01-01"), T("2025-01-31"), T("2025-03-02")],
                      "source": ["provider", "external", "provider"], "n_doses": [1, 1, 3], "days_since_previous_visit": [np.nan, 30, 30]})
    h = ph.history_features(v).set_index("visit_date")
    last = h.loc[T("2025-03-02")]
    assert last["visit_count_before"] == 3 and last["external_visit_share"] == pytest.approx(1 / 3)
    assert last["has_multi_dose_visit"] == 1 and last["last_visit_gap_days"] == 30 and last["mean_visit_gap_days"] == 30 and last["last_visit_dose_count"] == 3
    # a visit after the spell start must not change the features of the start row
    later = pd.concat([v, pd.DataFrame({"customer_id": "k1", "visit_date": [T("2025-06-01")], "source": "external", "n_doses": 5, "days_since_previous_visit": 91})])
    pd.testing.assert_series_equal(ph.history_features(later).set_index("visit_date").loc[T("2025-03-02")], last)


def test_preprocessor_is_fitted_on_training_rows_only_and_round_trips(tmp_path):
    stub = make_stub(60)
    feat = ph.spell_features(stub["spells"], stub["visits"], stub["customer"])
    t = ph.build_person_days(stub["spells"], feat, stub["candidates"], cutoff=CUT, no_visit_block_days=7).table
    pre = ph.date_preprocessor().fit(t, t["training_weight"].to_numpy())
    mean_before = dict(pre.means)
    outlier = t.iloc[:3].copy()
    outlier["age_at_day_months"] = 1e6
    outlier["sex"] = "other"
    matrix = pre.transform(outlier)  # transforming never changes what was learned
    assert pre.means == mean_before
    assert matrix.shape[1] == len(pre.column_names) and matrix.dtype == np.float32
    sex_cols = [i for i, n in enumerate(pre.column_names) if n.startswith("sex=")]
    assert matrix[:, sex_cols].sum() == 0  # an unseen category gets all zeros
    pre.save(tmp_path / "p.json")
    again = ph.HazardPreprocessor.load(tmp_path / "p.json")
    np.testing.assert_allclose(again.transform(t.iloc[:20]), pre.transform(t.iloc[:20]))


def test_hazard_is_validation_customer_share_and_stability():
    ids = pd.Index([f"c{i}" for i in range(5000)])
    a = ph.hazard_is_validation_customer(ids, seed=1)
    assert a.mean() == pytest.approx(0.15, abs=0.02)
    np.testing.assert_array_equal(a, ph.hazard_is_validation_customer(ids, seed=1))


def test_candidate_rows_one_per_candidate_with_merged_diseases():
    stub = make_stub(30)
    feat = ph.spell_features(stub["spells"], stub["visits"], stub["customer"])
    rows = ph.build_candidate_rows(stub["spells"], feat, stub["candidates"])
    n_event = int(stub["spells"]["event"].sum())
    assert len(rows) == 2 * n_event  # candidates A (two disease rows merged) and B
    a = rows[rows["n_diseases"] == 2]
    assert len(a) == n_event and set(a["diseases"].iloc[0]) == {"d1", "d2"}


# ---- the dose rows are not subsampled, so the dose fit sees every row -----------
def test_there_is_no_dose_row_subsampling_function_any_more():
    assert not hasattr(ph, "subsample_dose_rows")


# ---- dose-history features ---------------------------------------------------------------
def _doses(rows):
    return pd.DataFrame(rows, columns=["customer_id", "patient_regimen_id", "dose_no", "vaccine_id", "completed_on", "due_date"])


def test_dose_history_features_example_cutoff_and_missing_flag():
    d = _doses([
        ("k1", "r1", 1, 10, T("2025-01-01"), pd.NaT),               # dose 1: no due date, excluded from the delay
        ("k1", "r1", 2, 11, T("2025-02-10"), T("2025-01-31")),      # other product (switch), 10 days late
        ("k1", "r1", 3, 11, T("2025-03-05"), T("2025-03-12")),      # same product, 7 days early
        ("k1", "r1", 4, 12, T("2025-12-01"), T("2025-04-01")),      # after the cut-off: ignored
        ("k2", "r9", 1, 20, T("2025-01-01"), pd.NaT),               # only a first dose: no delay at all
    ])
    out = ph.dose_history_features(d, T("2025-06-30"), all_keys=["k1", "k2", "k3"]).set_index("customer_id")
    assert out.loc["k1", "past_switch_count"] == 1 and out.loc["k1", "mean_past_delay_days"] == pytest.approx((10 - 7) / 2)
    assert out.loc["k1", "is_past_delay_missing"] == 0 and out.loc["k1", "n_delay_excluded"] == 1
    assert out.loc["k2", "past_switch_count"] == 0 and out.loc["k2", "mean_past_delay_days"] == 0.0 and out.loc["k2", "is_past_delay_missing"] == 1
    assert out.loc["k3", "is_past_delay_missing"] == 1  # a customer without doses: empty values, flagged
    # the cut-off is an explicit argument: moving it to the end of the year brings dose 4 in
    later = ph.dose_history_features(d, T("2026-01-01")).set_index("customer_id")
    assert later.loc["k1", "past_switch_count"] == 2
    # a Series of cut-offs per customer gives the same values as the scalar
    series = ph.dose_history_features(d, pd.Series({"k1": T("2025-06-30"), "k2": T("2025-06-30")})).set_index("customer_id")
    assert series.loc["k1", "past_switch_count"] == 1 and "k3" not in series.index


# ---- visits known at the spell start (no later information leaks in) -------------------------------------------------------
def test_history_at_starts_ignores_visits_entered_after_the_spell_start():
    v = pd.DataFrame({
        "customer_id": "k1",
        "visit_date": [T("2024-01-01"), T("2024-02-01"), T("2024-03-01")],
        "entered_in_system_date": [T("2024-01-01"), T("2024-05-10"), T("2024-03-01")],  # the February visit was entered in May
        "source": ["provider", "external", "provider"], "n_doses": [1, 4, 1], "days_since_previous_visit": [np.nan, 31, 29]})
    starts = pd.DataFrame({"key": ["s1"], "customer_id": ["k1"], "start_date": [T("2024-03-01")]})
    h = ph.history_at_starts(v, starts).iloc[0]
    assert h["visit_count_before"] == 2 and h["external_visit_share"] == 0 and h["has_multi_dose_visit"] == 0  # the external visit is not seen
    assert h["last_visit_gap_days"] == 60 and h["mean_visit_gap_days"] == 60 and h["has_no_history"] == 0  # gap recomputed: 2024-01-01 to 2024-03-01
    later = ph.history_at_starts(v, pd.DataFrame({"key": ["s2"], "customer_id": ["k1"], "start_date": [T("2024-06-01")]})).iloc[0]
    assert later["has_no_history"] == 1  # no visit starts that day
    # without the entered_in_system_date column the old rule (every dated visit) applies
    old = ph.history_at_starts(v.drop(columns="entered_in_system_date"), starts).iloc[0]
    assert old["visit_count_before"] == 3 and old["external_visit_share"] == pytest.approx(1 / 3)


def test_history_gaps_are_recomputed_from_the_dates_not_read_from_the_stored_column():
    # the stored gap (3531 days) points to a visit that is not in the table; the gap must follow the visits given
    v = pd.DataFrame({"customer_id": "k1", "visit_date": [T("2025-05-29"), T("2025-09-01")], "source": "provider",
                      "n_doses": [1, 1], "days_since_previous_visit": [3531.0, 96.0]})
    h = ph.history_features(v).set_index("visit_date")
    assert h.loc[T("2025-05-29"), "last_visit_gap_days"] == 0 and h.loc[T("2025-05-29"), "mean_visit_gap_days"] == 0
    assert h.loc[T("2025-09-01"), "last_visit_gap_days"] == 95 and h.loc[T("2025-09-01"), "mean_visit_gap_days"] == 95  # 2025-05-29 to 2025-09-01
    no_gap_column = ph.history_features(v.drop(columns="days_since_previous_visit"))  # the column is not needed any more
    assert len(no_gap_column) == 2


def test_dose_history_features_ignore_a_due_date_computed_from_a_dose_not_known_at_the_cut_off():
    # dose 1 of the course was given later (and entered later) than dose 2: the due date of dose 2 comes from that later dose
    d = _doses([
        ("k1", "r1", 1, 10, T("2024-10-09"), pd.NaT),
        ("k1", "r1", 2, 11, T("2024-03-09"), T("2024-11-08")),
    ])
    at_start = ph.dose_history_features(d, T("2024-03-09")).iloc[0]
    assert at_start["is_past_delay_missing"] == 1 and at_start["n_delay_excluded"] == 1  # the due date is not usable at that date
    later = ph.dose_history_features(d, T("2025-01-01")).iloc[0]
    assert later["is_past_delay_missing"] == 0 and later["mean_past_delay_days"] == (T("2024-03-09") - T("2024-11-08")).days


def test_history_filter_equals_the_shared_filter_visits_entered_by():
    """The per-spell filter of history_at_starts keeps the same visits as the shared function preprocess_inputs.visits_entered_by."""
    from schedpred import preprocess_inputs as pi
    v = pd.DataFrame({
        "customer_id": "k1", "visit_date": [T("2024-01-01"), T("2024-02-01"), T("2024-03-01")],
        "entered_in_system_date": [T("2024-01-01"), T("2024-05-10"), T("2024-03-01")],  # the February visit was entered in May
        "source": ["provider", "external", "provider"], "n_doses": [1, 4, 1]})
    for start in ("2024-03-01", "2024-06-01"):
        starts = pd.DataFrame({"key": ["a"], "customer_id": ["k1"], "start_date": [T(start)]})
        kept = pi.visits_entered_by(v, T(start))
        h = ph.history_at_starts(v, starts).iloc[0]
        assert h["visit_count_before"] == len(kept)


# ---- open planned-dose features of the date part -------
def _planned_dose_rows():
    def r(c, created, completed=None, source="internal"):
        return {"dose_id": f"{c}-{created}", "customer_id": c, "source": source, "completed_on": pd.Timestamp(completed) if completed else pd.NaT,
                "schedule_created_at": pd.Timestamp(created)}
    return pd.DataFrame([r("k1", "2021-01-05"), r("k1", "2025-10-10"), r("k2", "2025-08-01", "2025-09-01"), r("k3", "2025-10-30", source="external")])


def test_open_planned_dose_state_calls_the_shared_function_with_one_date_per_spell():
    spells = pd.DataFrame({"spell_id": ["s1", "s2", "s3", "s4"], "customer_id": ["k1", "k1", "k2", "zz"],
                           "start_date": pd.to_datetime(["2025-10-31", "2025-09-01", "2025-10-31", "2025-10-31"])})
    out = ph.open_planned_dose_state(_planned_dose_rows(), spells).set_index("spell_id")
    assert out["has_open_planned_dose"].to_dict() == {"s1": True, "s2": True, "s3": False, "s4": False}
    assert out.loc["s1", "newest_open_planned_dose_age_days"] == 21  # the row created 2025-10-10, the newest of k1 (the 2021 row is older)
    assert out.loc["s2", "newest_open_planned_dose_age_days"] == 1700  # the same customer on an earlier date: only the 2021 row exists then
    assert pd.isna(out.loc["s3", "newest_open_planned_dose_age_days"]) and pd.isna(out.loc["s4", "newest_open_planned_dose_age_days"])


def test_due_index_uses_the_shared_open_state_and_the_candidate_fallback_gives_the_same_values():
    cand = pd.DataFrame({
        "spell_id": ["a", "a", "a", "b", "c"], "candidate_id": ["a1", "a2", "a3", "b1", "c1"], "candidate_kind": ["new_disease"] * 5,
        "days_until_due_date": [pd.NA] * 5, "is_interval_missing": [False] * 5,
        "has_open_planned_dose": [1, 1, 0, 1, 0], "open_planned_dose_age_days": [19, 59, pd.NA, 59, pd.NA]})
    cand["open_planned_dose_age_days"] = cand["open_planned_dose_age_days"].astype("Int64")
    ids = pd.Index(["a", "b", "c", "d"])
    fallback = ph.DueIndex(ids, cand)  # a: two open rows, the newest is 19 days old
    assert fallback.customer_has_open_planned_dose.tolist() == [1, 1, 0, 0]
    assert fallback.open_planned_dose_age_at_start.tolist() == [19.0, 59.0, 0.0, 0.0]
    state = pd.DataFrame({"spell_id": ["a", "b", "c", "d"], "has_open_planned_dose": [True, True, False, False],
                          "newest_open_planned_dose_age_days": pd.array([19, 59, pd.NA, pd.NA], dtype="Int64")})
    shared = ph.DueIndex(ids, cand, open_state=state.iloc[::-1])  # the order of the state does not matter
    assert shared.customer_has_open_planned_dose.tolist() == [1, 1, 0, 0]
    assert shared.open_planned_dose_age_at_start.tolist() == [19.0, 59.0, 0.0, 0.0]


def test_open_planned_dose_by_day_grows_the_age_by_one_per_day_and_is_zero_without_an_open_row():
    has, age, log_age = ph.open_planned_dose_by_day(np.array([1, 1, 0]), np.array([19.0, 59.0, 0.0]), np.array([0, 5, 5]))
    assert has.tolist() == [1, 1, 0] and age.tolist() == [19.0, 64.0, 0.0]
    assert log_age[0] == pytest.approx(np.log(20.0)) and log_age[1] == pytest.approx(np.log(65.0)) and log_age[2] == 0.0  # age 0 gives log 0
    assert has.dtype == np.int8 and age.dtype == np.float32


def test_the_dose_part_gets_open_planned_dose_age_days_and_fills_zero_without_an_open_row():
    assert "open_planned_dose_age_days" in ph.DOSE_NUMERIC and "has_open_planned_dose" in ph.DOSE_NUMERIC
    stub = make_stub(20)
    cand = ph.candidate_level(stub["candidates"])
    feats = ph.candidate_features(cand, np.full(len(cand), 30), pd.Series([T("2025-03-01")] * len(cand)))
    booked = feats["has_open_planned_dose"].to_numpy() == 1
    assert (feats.loc[booked, "open_planned_dose_age_days"] == 19.0).all()
    assert (feats.loc[~booked, "open_planned_dose_age_days"] == 0.0).all() and not feats["open_planned_dose_age_days"].isna().any()


def test_the_dose_part_log_age_is_zero_without_an_open_row_and_log_of_one_plus_age_otherwise():
    assert ph.LOG_OPEN_PLANNED_DOSE_AGE in ph.DOSE_NUMERIC and ph.LOG_NEWEST_OPEN_PLANNED_DOSE_AGE in ph.DATE_NUMERIC
    assert {"customer_has_open_planned_dose", "newest_open_planned_dose_age_days"} <= set(ph.DATE_NUMERIC)
    stub = make_stub(20)
    cand = ph.candidate_level(stub["candidates"])
    feats = ph.candidate_features(cand, np.full(len(cand), 30), pd.Series([T("2025-03-01")] * len(cand)))
    booked = feats["has_open_planned_dose"].to_numpy() == 1
    assert feats.loc[booked, ph.LOG_OPEN_PLANNED_DOSE_AGE].to_numpy() == pytest.approx(np.log(20.0))  # age 19
    assert (feats.loc[~booked, ph.LOG_OPEN_PLANNED_DOSE_AGE] == 0.0).all()


# ---- test periods: the open planned-dose state is that of the origin; the final candidate columns ------------------
def test_open_planned_dose_age_counts_from_the_day_of_the_prediction_date():
    has, age, log_age = ph.open_planned_dose_by_day(np.array([1, 1]), np.array([19.0, 19.0]), np.array([5, 35]), np.array([0, 30]))
    assert age.tolist() == [24.0, 24.0]  # training period: day 5; test period that had waited 30 days at the origin: day 35
    assert log_age[0] == pytest.approx(np.log(25.0))
    _, before, _ = ph.open_planned_dose_by_day(np.array([1]), np.array([19.0]), np.array([10]), np.array([30]))
    assert before.tolist() == [0.0]  # a day before the prediction date is cut at 0 (those days are already past)


def test_due_index_with_step_day_moves_the_age_of_the_open_row_from_the_origin():
    cand = pd.DataFrame({"spell_id": ["t1"], "candidate_id": ["a"], "disease": "d", "candidate_kind": "series_in_progress", "has_open_planned_dose": 1,
                         "days_until_due_date": [45.0], "is_interval_missing": [False], "open_planned_dose_age_days": [19]})
    cand["open_planned_dose_age_days"] = cand["open_planned_dose_age_days"].astype("Int64")
    f = ph.DueIndex(pd.Index(["t1"]), cand, np.array([30])).features(np.array([0, 0]), np.array([30, 45]))
    assert f["newest_open_planned_dose_age_days"].tolist() == [19.0, 34.0]
    # days_until_due_date counts from the first day of the waiting period (Data Analysis item 46): day 45 is the due date, distance 0
    assert f["days_after_due_date"].tolist() == [-15.0, 0.0]


def test_candidate_history_features_have_no_missing_value_and_follow_the_final_table():
    cand = pd.DataFrame({
        "spell_id": ["s", "s"], "candidate_id": ["a", "b"], "disease": ["d1", "d2"], "regimen_id": [1, 2], "dose_no": [2, 1],
        "candidate_kind": ["series_in_progress", "new_disease"], "has_open_planned_dose": [1, 0],
        "open_planned_dose_age_days": pd.array([19, pd.NA], dtype="Int64"), "days_until_due_date": [28.0, np.nan], "is_interval_missing": [False, True],
        "is_completed_regimen": [False, False], "n_doses_received": pd.array([1, 0], dtype="Int64"),
        "days_since_last_dose": pd.array([30, pd.NA], dtype="Int64"), "is_within_launched_age_range": [True, True],
        "is_older_than_every_max_age": [False, False], "has_waiting_time_regimen": [False, True],
        "waiting_time_end_date": pd.to_datetime([pd.NaT, "2026-01-10"])})
    lvl = ph.candidate_level(cand)
    feats = ph.candidate_features(lvl, np.array([10, 10]), pd.Series(pd.to_datetime(["2025-03-11", "2025-03-11"])))  # the prediction date is 2025-03-01
    assert feats["n_doses_received"].tolist() == [1.0, 0.0] and feats["days_since_last_dose"].tolist() == [30.0, 0.0]
    assert feats["has_waiting_time_regimen"].tolist() == [0.0, 1.0]
    assert feats["days_until_waiting_time_end"].tolist() == [0.0, 315.0]  # 2025-03-01 to 2026-01-10
    assert not feats.isna().any().any()
    for name in ("is_completed_regimen", "n_doses_received", "days_since_last_dose", "is_within_launched_age_range", "is_older_than_every_max_age",
                 "has_waiting_time_regimen", "days_until_waiting_time_end"):
        assert name in ph.DOSE_NUMERIC


def test_the_same_open_row_ages_from_each_periods_own_prediction_date():
    stub = make_stub(20, seed=7)
    index = ph.DueIndex(pd.Index(stub["spells"]["spell_id"].iloc[:3]), stub["candidates"], np.array([0, 30, 60]))
    f = index.features(np.array([0, 1, 2]), np.array([40, 40, 40]))
    # the stub open row is 19 days old on the prediction date; day 40 of the three periods: 19 + 40, 19 + 10, and 19 - 20 cut at 0
    assert f["newest_open_planned_dose_age_days"].tolist() == [59.0, 29.0, 0.0]


def test_weighted_moments_by_groups_equal_the_one_pass_mean_and_variance():
    rng = np.random.default_rng(3)
    values = rng.normal(loc=[5.0, -2.0], scale=[3.0, 0.5], size=(1000, 2))
    weight = rng.uniform(0.5, 14.0, size=1000)
    moments = ph.WeightedMoments(2)
    for part in np.array_split(np.arange(1000), 7):  # seven groups of unequal sizes
        moments.add(values[part], weight[part])
    mean = (values * weight[:, None]).sum(axis=0) / weight.sum()
    variance = (((values - mean) ** 2) * weight[:, None]).sum(axis=0) / weight.sum()
    np.testing.assert_allclose(moments.mean, mean, rtol=0, atol=1e-12)
    np.testing.assert_allclose(moments.variance, variance, rtol=1e-12)
    assert moments.total == pytest.approx(weight.sum())


def test_combine_weekday_checks_adds_the_counts_and_recomputes_the_share():
    one = pd.DataFrame({"weekday": ph.WEEKDAY_NAMES, "true_no_visit_days": 1000, "kept_rows": 10, "kept_weight_days": [1000, 1000, 1000, 1000, 1000, 1000, 1002]})
    two = one.assign(true_no_visit_days=1000, kept_weight_days=[1000, 1000, 1000, 1000, 1000, 1000, 1004])
    out = ph.combine_weekday_checks([one, two])
    assert out["true_no_visit_days"].tolist() == [2000] * 7 and out["kept_rows"].tolist() == [20] * 7
    assert out["difference_share"].iloc[6] == pytest.approx(6 / 2000) and not out["outside_tolerance"].any()
