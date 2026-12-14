import numpy as np
import pandas as pd
import pytest

from schedpred import evaluation_truth as et

ORIGIN, END = pd.Timestamp("2025-10-31"), pd.Timestamp("2026-10-31")


def _tables():
    spells = pd.DataFrame({"customer_id": ["A", "B", "A"], "spell_id": ["A#1#test", "B#1#test", "A#0#train"],
                           "split": ["test", "test", "train"], "sample_weight": [14.38, 30.0, 14.38],
                           "days_waited_at_origin": [60, 10, pd.NA]})
    visits = pd.DataFrame({
        "customer_id": ["A", "A", "A", "B", "B"],
        "visit_date": pd.to_datetime(["2025-09-01", "2025-12-10", "2026-02-01", "2025-10-21", "2026-11-30"]),
        "source": ["provider"] * 5,
        "diseases": [["flu"], ["flu", "hep"], ["flu"], ["flu"], ["flu"]]})
    customer = pd.DataFrame({"customer_id": ["A", "B"], "strata_id": ["s1", "s2"],
                             "birth_date": pd.to_datetime(["2025-01-01", "1990-01-01"]),
                             "first_package_date": pd.to_datetime(["2025-09-01", None]),
                             "first_single_date": pd.to_datetime([None, "2025-10-21"])})
    cand = pd.DataFrame({"spell_id": ["A#1#test", "B#1#test"], "candidate_id": ["A#R1#2", "B#R2#1"],
                         "disease": ["flu", "flu"], "regimen_id": [1, 2], "dose_no": [2, 1],
                         "candidate_kind": ["series_in_progress", "series_in_progress"], "has_open_planned_dose": [0, 0],
                         "due_date": pd.to_datetime(["2025-09-30", None])})
    return spells, visits, customer, cand


def test_truth_rows_days_and_groups():
    spells, visits, customer, cand = _tables()
    t = et.build_truth(spells, visits, customer, cand, ORIGIN, END).set_index("customer_id")
    assert list(t.columns) == list(et.TRUTH_COLUMNS[1:])
    assert t.loc["A", "visit_day_1"] == 40 and t.loc["A", "visit_day_2"] == 93
    assert t.loc["A", "diseases_1"] == ("flu", "hep") and t.loc["A", "event"] == 1
    # B's next visit is after the last observed day: no visit seen, time is the full follow-up
    assert t.loc["B", "event"] == 0 and t.loc["B", "time_day"] == 365 and pd.isna(t.loc["B", "visit_day_1"])
    assert t.loc["A", "history_group"] == "1 visit" and t.loc["A", "customer_type"] == "package"
    assert t.loc["A", "overdue_at_origin"] == 1 and t.loc["B", "overdue_at_origin"] == 0


def test_overdue_counts_customers_with_only_empty_due_dates():
    spells, _, _, cand = _tables()
    overdue, n_empty = et.overdue_customers(cand, spells, ORIGIN)
    assert overdue == {"A"} and n_empty == 1


def test_history_group_labels():
    assert list(et.history_group(pd.Series([1, 3, 7]))) == ["1 visit", "2-4 visits", "5+ visits"]


def test_given_candidates_step1_matches_the_disease_given():
    spells, visits, customer, cand = _tables()
    truth = et.build_truth(spells, visits, customer, cand, ORIGIN, END)
    dh = pd.DataFrame({"customer_id": ["A", "A"], "source": ["internal", "internal"],
                       "completed_on": pd.to_datetime(["2025-12-10 09:00", "2025-12-10 09:00"]),
                       "regimen_id": [1, 7], "dose_no": [2, 1], "disease_list": ["flu", "hep"]})
    out = et.given_candidates_step1(dh, cand, spells, truth, ORIGIN)
    assert out.to_dict("records") == [{"customer_id": "A", "candidate_id": "A#R1#2", "disease": "flu"}]


def test_candidate_level_with_a_dose_outside_the_candidate_list():
    from schedpred import evaluation as ev

    spells, visits, customer, cand = _tables()
    truth = et.build_truth(spells, visits, customer, cand, ORIGIN, END)
    dh = pd.DataFrame({"customer_id": ["A", "A"], "source": ["internal", "internal"],
                       "completed_on": pd.to_datetime(["2025-12-10 09:00", "2025-12-10 09:00"]),
                       "regimen_id": [1, 7], "dose_no": [2, 1], "disease_list": ["flu", "hep"]})
    given = et.given_candidates_step1(dh, cand, spells, truth, ORIGIN)
    doses = et.true_doses_step1(dh, truth, ORIGIN)
    assert len(doses) == 2 and len(given) == 1
    pred = ev.NextVisitPrediction(np.array(["A", "B"]), np.zeros((2, 731)),
                                  pd.DataFrame({"customer_id": ["A"], "candidate_id": ["A#R1#2"], "disease": ["flu"], "prob": [0.9]}))
    out = ev.evaluate_candidate_level(pred, cand, spells, given, doses, 0.5).iloc[0]
    assert out.share_true_doses_not_candidates == pytest.approx(0.5) and out.recall_ceiling == pytest.approx(0.5)
    assert out.precision == pytest.approx(1.0) and out.recall_of_all_true_doses == pytest.approx(0.5)


def test_missed_doses_by_age_group():
    from schedpred import evaluation as ev

    truth = pd.DataFrame({"customer_id": ["A", "B"], "age_bin": ["0-1m", "2-4y"]})
    doses = pd.DataFrame({"customer_id": ["A", "A", "B"], "regimen_id": [1, 2, 3], "dose_no": 1})
    given = pd.DataFrame({"customer_id": ["A"], "candidate_id": ["A#1"], "disease": ["flu"]})
    out = ev.missed_doses_by_age(truth, given, doses).set_index("age_bin")
    assert out.loc["0-1m", "share_missed"] == pytest.approx(0.5) and out.loc["2-4y", "share_missed"] == pytest.approx(1.0)


def test_missed_doses_train_share():
    spells = pd.DataFrame({"spell_id": ["s1"], "customer_id": ["A"], "split": ["train"], "event": [1],
                           "end_date": pd.to_datetime(["2024-03-01"])})
    cand = pd.DataFrame({"spell_id": ["s1"], "disease": ["flu"]})
    dh = pd.DataFrame({"customer_id": ["A", "A", "A"], "source": "internal", "completed_on": pd.to_datetime(["2024-03-01 10:00"] * 3),
                       "regimen_id": [1, 7, 9], "dose_no": [2, 1, 1], "disease_list": ["flu", "hep", "polio"]})
    out = et.missed_doses_train(spells, cand, dh)
    assert out["n_true_doses"] == 3 and out["n_candidates"] == 1 and out["share_missed"] == pytest.approx(2 / 3)


def test_a_dose_that_could_be_started_is_never_overdue():
    spells = pd.DataFrame({"customer_id": ["A", "B", "C"], "spell_id": ["a", "b", "c"], "split": "test"})
    cand = pd.DataFrame({"spell_id": ["a", "b", "c"], "candidate_id": ["a1", "b1", "c1"], "candidate_kind": ["new_disease", "new_disease", "series_in_progress"],
                         "has_open_planned_dose": [0, 1, 0], "due_date": pd.to_datetime(["2025-01-01"] * 3)})
    overdue, _ = et.overdue_customers(cand, spells, ORIGIN)
    # A: a new-disease candidate with no planned-dose row is not overdue; B: with an open planned-dose row and past due; C: next dose of a series in progress, past due
    assert overdue == {"B", "C"}


def test_vaccine_category_comes_from_the_candidate_doses_at_the_origin():
    spells = pd.DataFrame({"customer_id": ["A", "B"], "spell_id": ["a", "b"], "split": "test"})
    cand = pd.DataFrame({"spell_id": ["a", "a", "b"], "candidate_id": ["a1", "a2", "b1"], "disease": ["measles", "flu", "tetanus"],
                         "due_date": pd.to_datetime(["2025-12-01", "2025-11-01", None])})
    labels = et.candidate_category_labels(cand, spells, {"flu": "yearly", "measles": "infant series"})
    assert labels["A"] == "yearly"  # the earliest due candidate is flu
    assert pd.isna(labels["B"])  # tetanus is not in the table


# --- the six vaccine groups ---------------------------------------------------------------------------

def test_vaccine_group_rule_of_the_six_groups():
    assert et.vaccine_group("Viêm gan B", 60) == "infant series"
    assert et.vaccine_group("Viêm gan B", 2 * 365.25) == "pre-school booster"
    assert et.vaccine_group("Uốn ván", 7 * 365.25 + 200) == "pre-school booster"  # the Td booster is given at 7 years
    assert et.vaccine_group("Uốn ván", 8 * 365.25) == "adolescent"
    assert et.vaccine_group("Viêm gan B", 18 * 365.25) == "adult"
    assert et.vaccine_group("Cúm", 30) == "seasonal" and et.vaccine_group("Covid-19", 9000) == "seasonal"
    assert et.vaccine_group("Dại", 100) == "other (travel and high-risk)" and et.vaccine_group("Phòng các bệnh đường hô hấp dưới do RSV", 9000) == "other (travel and high-risk)"
    assert et.vaccine_group("Sởi", None) is None
    assert len(et.SEASONAL_DISEASES) + len(et.OTHER_DISEASES) == 10 and len(et.VACCINE_GROUPS) == 6


def test_candidate_vaccine_groups_use_the_age_at_the_due_date():
    spells = pd.DataFrame({"spell_id": ["A#t", "B#t"], "customer_id": ["A", "B"], "split": ["test", "test"]})
    cand = pd.DataFrame({"spell_id": ["A#t", "A#t", "B#t"], "disease": ["Viêm gan B", "Cúm", "Viêm gan B"],
                         "due_date": pd.to_datetime(["2026-01-01", "2026-01-01", None])})
    customer = pd.DataFrame({"customer_id": ["A", "B"], "birth_date": pd.to_datetime(["2025-11-01", "2000-01-01"])})
    out = et.candidate_vaccine_groups(cand, spells, customer, ORIGIN)
    assert out[("A", "Viêm gan B")] == "infant series" and out[("A", "Cúm")] == "seasonal"
    assert out[("B", "Viêm gan B")] == "adult"  # no due date: the age at the origin


def test_a_visit_more_than_730_days_after_the_previous_visit_is_marked():
    spells = pd.DataFrame({"customer_id": ["A", "B"], "spell_id": ["A#1", "B#1"], "split": "test", "sample_weight": 1.0,
                           "days_waited_at_origin": [700, 60]})
    visits = pd.DataFrame({"customer_id": ["A", "B"], "visit_date": pd.to_datetime(["2026-01-20", "2025-12-10"]), "source": "provider",
                           "diseases": [["flu"], ["flu"]]})
    customer = pd.DataFrame({"customer_id": ["A", "B"], "strata_id": "s", "birth_date": pd.to_datetime(["2020-01-01"] * 2),
                             "first_package_date": pd.NaT, "first_single_date": pd.NaT})
    cand = pd.DataFrame({"spell_id": ["A#1", "B#1"], "candidate_id": ["A#c", "B#c"], "disease": "flu", "regimen_id": 1, "dose_no": 1,
                         "candidate_kind": "new_disease", "has_open_planned_dose": 0, "due_date": pd.NaT, "days_until_due_date": pd.NA})
    out = et.build_truth(spells, visits, customer, cand, ORIGIN, END).set_index("customer_id")
    # A: 700 days waited + 81 days to 2026-01-20 = 781 > 730; B: 60 + 40 = 100
    assert out.loc["A", "is_visit_beyond_730_days"] == 1 and out.loc["B", "is_visit_beyond_730_days"] == 0


def test_true_dose_sets_are_one_row_per_dose_with_its_diseases():
    truth = pd.DataFrame({"customer_id": ["A"], "visit_day_1": [40.0]})
    d = pd.DataFrame({"customer_id": "A", "source": "internal", "completed_on": pd.to_datetime(["2025-12-10"] * 3 + ["2025-09-01"]),
                      "regimen_id": [1, 1, 2, 3], "dose_no": [2, 2, 1, 1], "disease_list": ["flu | hep", "flu | hep", "rota", "old"]})
    out = et.true_dose_sets_step1(d, truth, ORIGIN)  # the visit is on 2025-12-10; the dose of 2025-09-01 is another visit
    assert len(out) == 2 and set(out.diseases) == {("flu", "hep"), ("rota",)}
