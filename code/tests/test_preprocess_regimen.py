import pandas as pd

from schedpred import config
from schedpred import preprocess_regimen as pr


def regimen():
    return pd.DataFrame({
        "regimen_id": [1, 1, 1, 2, 2, 3, 3, 3],
        "dose_no": [1, 2, 3, 1, 2, 1, 1, 2],
        "n_doses": [3, 3, 3, 0, 0, 2, 2, 2],
        "interval_days": [30.0, None, None, 0.0, 0.0, 10.0, 10.0, None],
        "interval_type": [1, 1, 1, 1, 1, 1, 1, 1],
        "disease_list": ["A"] * 8, 
    })


def test_duplicates_removed_and_logged():
    clean, flags, notes = pr.clean_regimen(regimen())
    assert len(clean) == 7 and "1 duplicate" in notes[0]
    assert not clean.duplicated(["regimen_id", "dose_no"]).any()


def test_last_dose_is_highest_dose_no_not_n_doses():
    clean, flags, _ = pr.clean_regimen(regimen())
    last = flags[flags.is_last_dose].set_index("regimen_id").dose_no.to_dict()
    assert last == {1: 3, 2: 2, 3: 2}  # regimen 2 has n_doses 0


def test_missing_only_before_the_last_dose():
    _, flags, _ = pr.clean_regimen(regimen())
    f = flags.set_index(["regimen_id", "dose_no"])
    assert f.loc[(1, 2), "is_interval_missing"] and not f.loc[(1, 3), "is_interval_missing"]
    assert not f.loc[(3, 2), "is_interval_missing"]  # empty on the last dose: normal


def test_zero_before_the_last_dose_means_same_day_and_is_kept():
    clean, flags, _ = pr.clean_regimen(regimen())
    f = flags.set_index(["regimen_id", "dose_no"])
    assert f.loc[(2, 1), "is_next_dose_same_day"] and not f.loc[(2, 2), "is_next_dose_same_day"]
    assert clean.loc[(clean.regimen_id == 2) & (clean.dose_no == 1), "interval_days"].iloc[0] == 0
    assert (clean.interval_days.dropna() == regimen().drop_duplicates(["regimen_id", "dose_no"]).interval_days.dropna()).all()


def test_attach_flags_keeps_row_count():
    _, flags, _ = pr.clean_regimen(regimen())
    d = pd.DataFrame({"regimen_id": [1, 1, 2, 9], "dose_no": [2, 3, 1, 1], "dose_id": list("abcd")})
    out = pr.attach_interval_flags(d, flags)
    assert len(out) == 4
    assert out.is_interval_missing.tolist() == [True, False, False, False]
    assert out.is_next_dose_same_day.tolist() == [False, False, True, False]


def test_empty_interval_report_counts_doses():
    clean, flags, _ = pr.clean_regimen(regimen())
    doses = pd.DataFrame({"dose_id": list("abc"), "regimen_id": [1, 1, 1], "dose_no": [2, 2, 3],
                          "source": ["internal"] * 3,
                          "completed_on": pd.to_datetime(["2024-01-01", "2020-01-01", "2024-02-01"])})
    rep = pr.empty_interval_report(clean, flags, doses)
    assert rep.to_dict("records")[0]["doses_given"] == 2 and rep.iloc[0]["doses_given_2023_2026"] == 1
    assert list(rep.regimen_id) == [1]


def test_unit_check_reports_days():
    clean, _, _ = pr.clean_regimen(regimen())
    clean = clean.assign(interval_days=lambda d: d.interval_days.where(d.regimen_id != 3, 10.0))
    doses = pd.DataFrame({
        "patient_regimen_id": ["p", "p"], "regimen_id": [3, 3], "dose_no": [1, 2], "source": ["internal"] * 2,
        "completed_on": pd.to_datetime(["2024-01-01", "2024-01-12"])})
    out = pr.check_interval_unit(clean, doses)
    assert out.iloc[0]["share_days"] == 1.0 and out.iloc[0]["share_months"] == 0.0


def test_flags_are_never_empty_with_nullable_integers():
    r = regimen().assign(interval_days=lambda d: d.interval_days.astype("Int64"))
    _, flags, _ = pr.clean_regimen(r)
    assert flags[["is_last_dose", "is_interval_missing", "is_next_dose_same_day"]].dtypes.eq(bool).all()
    assert not flags.isna().any().any()


# --- first and last use dates of the regimens -------------------------------------------------

def _use_date_tables():
    """Regimens 306 (stopped), 555 (stopped, no date, no dose), 578 (in use, no date) and 307 (in use, an old provider dose)."""
    regimen = pd.DataFrame({
        "regimen_id": [306, 555, 578, 307], "is_active": [False, False, True, True],
        "regimen_created_at": pd.to_datetime(["2019-11-16 09:50", "2025-09-17 13:36", "2026-04-13 14:46", "2018-01-01 02:00"]),
        "regimen_first_use_date": pd.to_datetime(["2020-08-27", None, None, None]),
        "regimen_last_use_date": pd.to_datetime(["2025-01-01", None, None, None])})
    doses = pd.DataFrame({"regimen_id": [306, 306, 306, 307], "source": ["internal", "internal", "external", "internal"],
                          "completed_on": pd.to_datetime(["2019-11-18", "2026-03-02", "2015-01-01", "2019-05-05"])})
    return regimen, doses


def test_first_use_is_the_earliest_of_the_delivered_date_the_first_provider_dose_and_the_created_day():
    regimen, doses = _use_date_tables()
    out = pr.derive_use_dates(regimen, doses).set_index("regimen_id")
    assert out.loc[306, "regimen_first_use_date"] == pd.Timestamp("2019-11-16")  # created 2019-11-16, before the dose of 2019-11-18
    assert out.loc[555, "regimen_first_use_date"] == pd.Timestamp("2025-09-17")
    assert out.loc[578, "regimen_first_use_date"] == pd.Timestamp("2026-04-13")
    assert out.regimen_first_use_date.notna().all() and out.regimen_last_use_date.notna().all()


def test_the_created_day_is_taken_in_vietnam():
    late = pd.Series(pd.to_datetime(["2025-09-17 18:30"]))  # 01:30 on 2025-09-18 in Vietnam
    assert pr.vietnam_day(late).iloc[0] == pd.Timestamp("2025-09-18")
    assert pr.vietnam_day(late.dt.tz_localize("UTC")).iloc[0] == pd.Timestamp("2025-09-18")


def test_last_use_of_a_stopped_regimen_is_the_later_of_the_delivered_date_and_the_last_provider_dose_plus_one_day():
    regimen, doses = _use_date_tables()
    out = pr.derive_use_dates(regimen, doses).set_index("regimen_id")
    assert out.loc[306, "regimen_last_use_date"] == pd.Timestamp("2026-03-03")  # the external dose of 2015 is not used
    assert out.loc[555, "regimen_last_use_date"] == pd.Timestamp("2026-12-10")  # no date and no dose: the extraction date


def test_a_regimen_still_in_use_never_stops():
    regimen, doses = _use_date_tables()
    out = pr.derive_use_dates(regimen, doses).set_index("regimen_id")
    assert out.loc[578, "regimen_last_use_date"] == config.NO_STOP_DATE == pd.Timestamp("2099-12-31")
    assert out.loc[307, "regimen_last_use_date"] == config.NO_STOP_DATE  # its last provider dose is from 2019


def test_the_in_use_rule_on_the_derived_dates():
    regimen, doses = _use_date_tables()
    out = pr.derive_use_dates(regimen, doses).set_index("regimen_id")

    def in_use(rid, day):
        d = pd.Timestamp(day)
        return out.loc[rid, "regimen_first_use_date"] <= d < out.loc[rid, "regimen_last_use_date"]
    assert not in_use(555, "2025-09-16") and in_use(555, "2025-09-17")  # not in use before 2025-09-17
    assert in_use(307, "2026-10-31")  # in use at the extraction, with an old last dose
    assert in_use(555, "2026-12-09") and not in_use(555, "2026-12-10")  # stopped, no date and no dose: stops on 2026-12-10


def test_a_corrected_delivery_is_checked_against_the_current_dates():
    regimen, doses = _use_date_tables()
    current = pr.derive_use_dates(regimen, doses)
    same = regimen.rename(columns={"regimen_first_use_date": "regimen_first_date", "regimen_last_use_date": "regimen_last_date",
                                   "regimen_id": "IDPhacDo"})
    assert pr.check_use_dates(same, current, doses).empty  # the same dates: no rebuild
    earlier = same.assign(regimen_first_date=pd.to_datetime(["2018-01-01", None, None, None]))
    out = pr.check_use_dates(earlier, current, doses)
    assert list(out.regimen_id) == [306] and out.new_first_use_date.iloc[0] == pd.Timestamp("2018-01-01")


def test_a_regimen_is_in_use_on_the_day_of_its_last_provider_dose():
    regimen = pd.DataFrame({"regimen_id": [1], "is_active": [False], "regimen_created_at": pd.to_datetime(["2020-01-01"]),
                            "regimen_first_use_date": pd.to_datetime([None]), "regimen_last_use_date": pd.to_datetime([None])})
    doses = pd.DataFrame({"regimen_id": [1], "source": ["internal"], "completed_on": pd.to_datetime(["2026-10-01"])})
    last = pr.derive_use_dates(regimen, doses).regimen_last_use_date.iloc[0]
    assert last == pd.Timestamp("2026-10-02") and pd.Timestamp("2026-10-01") < last  # in use on 2026-10-01 (d < last), stopped on 2026-10-02


def test_a_maximum_age_above_110_years_becomes_150_years():
    table = pd.DataFrame({"max_age_days": pd.array([36525, 40177, 40178, 99999, 100740, 266633], dtype="Int64")})
    out, n = pr.cap_max_age(table)
    assert n == 4 and list(out.max_age_days) == [36525, 40177, 54750, 54750, 54750, 54750]
