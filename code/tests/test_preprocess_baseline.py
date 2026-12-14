import numpy as np
import pandas as pd
import pytest

from schedpred import preprocess_baseline as pb

ORIGIN = pd.Timestamp("2025-10-31")


def _vd():
    return pd.DataFrame({"vaccine_id": [1, 1, 2], "disease": ["measles", "rubella", "flu"], "n_doses": [5, 5, 3]})


def test_doses_by_disease_counts_each_disease_and_unmapped():
    wd = pd.DataFrame({"week_start": ["2025-02-03"] * 3, "vaccine_id": [1, 2, 9], "doses": [10, 4, 7]})
    out, info = pb.doses_by_disease(wd, _vd())
    assert out.set_index("disease").doses.to_dict() == {"flu": 4, "measles": 10, "rubella": 10}
    assert info["n_unknown_vaccine_id"] == 7 and info["share_left_out"] == pytest.approx(7 / 21)
    assert pb.doses_by_disease(wd, _vd(), "leave_out")[1]["share_left_out"] == pytest.approx(7 / 21)


def test_empty_vaccine_id_is_left_out_or_mapped_through_disease_list():
    wd = pd.DataFrame({"week_start": ["2025-02-03"] * 2, "vaccine_id": [2, np.nan], "doses": [4, 6],
                       "disease_list": ["flu", "flu | measles"]})
    left, info = pb.doses_by_disease(wd, _vd(), "leave_out")
    assert left.set_index("disease").doses.to_dict() == {"flu": 4} and info["n_empty_vaccine_id"] == 6
    assert info["share_left_out"] == pytest.approx(0.6)
    mapped, info2 = pb.doses_by_disease(wd, _vd(), "disease_list")
    assert mapped.set_index("disease").doses.to_dict() == {"flu": 10, "measles": 6} and info2["share_left_out"] == 0.0
    with pytest.raises(ValueError):
        pb.doses_by_disease(wd, _vd(), "guess")


def test_weekly_totals_keep_only_weeks_ended_by_the_origin_and_give_tet_offset():
    wd = pd.DataFrame({"week_start": pd.to_datetime(["2025-02-03", "2025-10-27", "2025-11-03"]),
                       "vaccine_id": 2, "doses": [1200, 50, 99]})
    cal = pd.DataFrame({"week_start": pd.to_datetime(["2025-02-03", "2025-10-27", "2025-11-03"]),
                        "weeks_to_tet": [1, 39, 40], "tet_date": pd.to_datetime(["2025-01-29"] * 3)})
    out = pb.weekly_totals_by_tet_offset(wd, cal, _vd(), ORIGIN)
    # the week of 2025-10-27 ends on 2025-11-02, after the origin, so only the first week stays
    assert list(out.week_start) == [pd.Timestamp("2025-02-03")] and out.weeks_to_tet.iloc[0] == 1
    assert out.cycle_year.iloc[0] == 2025
    with pytest.raises(ValueError):
        pb.weekly_totals_by_tet_offset(wd, cal, _vd(), None)


def test_km_censoring_keeps_late_doses_open():
    # 10 doses: 5 given on day 10; 5 censored at day 20 (not yet given at the origin): rate is 0.5 of those at risk
    t = np.array([10] * 5 + [20] * 5, float)
    e = np.array([1] * 5 + [0] * 5)
    s = pb._km_not_given(t, e, np.ones(10), np.array([0, 10, 365]))
    assert s[0] == 1.0 and s[1] == pytest.approx(0.5) and s[2] == pytest.approx(0.5)
    # five doses censored on day 5 leave before the day-10 events: only the 5 at risk on day 10 count, and all gave
    t2 = np.array([10] * 5 + [5] * 5, float)
    s2 = pb._km_not_given(t2, e, np.ones(10), np.array([365]))
    assert s2[0] == pytest.approx(0.0)  # only the 5 at risk at day 10 and all of them gave


def test_completion_rates_pool_small_groups():
    t = pd.DataFrame({"customer_id": "c", "candidate_id": "x", "regimen_id": 1, "dose_no": 2, "age_bin": "2-4y",
                      "customer_type": "single", "sample_weight": 1.0, "time": [10] * 8 + [300] * 2, "given": 1})
    out = pb.completion_rates(t)
    assert out.iloc[0].level == "overall" and out.iloc[0].rate == pytest.approx(1.0)


def test_pooled_spell_hazard():
    sp = pd.DataFrame({"split": "train", "end_date": pd.to_datetime(["2025-01-01"] * 4), "duration_days": [3, 3, 5, 5],
                       "days_before_training_start": 0, "event": [1, 0, 1, 1], "sample_weight": 1.0})
    h = pb.pooled_spell_hazard(sp, ORIGIN)
    assert h[2] == pytest.approx(1 / 4) and h[3] == 0 and h[4] == pytest.approx(1.0) and h[0] == 0 and len(h) == 731
