import pandas as pd

from schedpred import config, groups


def s(*dates):
    return pd.Series(pd.to_datetime(list(dates)))


def test_age_in_months_counts_completed_months():
    birth = s("2025-01-31", "2025-01-15", "2025-01-15")
    at = s("2025-02-28", "2025-02-14", "2025-02-15")
    assert groups.age_in_months(birth, at).tolist() == [1, 0, 1]


def test_age_bin_bounds_lower_included_upper_excluded():
    birth = pd.Timestamp("2020-01-10")
    at = s("2020-01-10", "2020-02-09", "2020-02-10", "2021-07-10", "2022-01-10", "2085-01-10")
    got = groups.age_bin(pd.Series([birth] * len(at)), at).tolist()
    assert got == ["0-1m", "0-1m", "1-2m", "18-24m", "2-4y", "65+"]


def test_age_bin_with_scalar_date():
    got = groups.age_bin(s("2025-08-01"), pd.Timestamp("2025-10-31"))
    assert got.tolist() == ["2-3m"]


def test_all_16_age_bins_reachable():
    birth = pd.Series([pd.Timestamp("1950-01-01")] * 16)
    at = pd.Series([pd.Timestamp("1950-01-01") + pd.DateOffset(months=m) for m in config.AGE_BIN_EDGES_MONTHS])
    assert groups.age_bin(birth, at).tolist() == list(config.AGE_BIN_LABELS)


def test_cohort_boundaries():
    d = s("2019-05-01", "2023-10-31", "2023-10-31", "2023-11-01", "2024-10-31", "2024-11-01", "2025-11-01",
          "2026-10-31")
    active = pd.Series([True, True, False, True, True, True, False, False])
    assert groups.cohort(d, active).tolist() == [
        "before_2023", "before_2023", "returning", "2023_24", "2023_24", "2024_25", "2025_26", "2025_26"]


def test_customer_type_at():
    pkg = s("2024-01-01", None, "2024-01-01", None)
    sgl = s(None, "2024-01-01", "2024-06-01", None)
    got = groups.customer_type_at(pkg, sgl, pd.Timestamp("2024-03-01")).tolist()
    assert got == ["package", "single", "package", "none"]
    assert groups.customer_type_at(pkg, sgl, pd.Timestamp("2024-06-01")).tolist()[2] == "hybrid"


def test_strata_id_round_trip():
    sid = groups.strata_id(pd.Series(["2023_24"]), pd.Series(["2-3m"]), pd.Series(["geo_north"]),
                           pd.Series(["hybrid"]))
    assert sid.tolist() == ["2023_24|2-3m|geo_north|hybrid"]
    parts = groups.split_strata_id(pd.Series(["2023_24 | 2-3m | geo_north | hybrid"]))
    assert parts.iloc[0].tolist() == ["2023_24", "2-3m", "geo_north", "hybrid"]


def test_week_start_is_monday():
    assert groups.week_start(s("2026-02-17", "2026-02-22")).tolist() == [pd.Timestamp("2026-02-16")] * 2


def test_customer_group_at_origin():
    origin = pd.Timestamp("2025-10-31")
    first = pd.Series(pd.to_datetime(["2022-03-01", "2022-03-01", "2025-12-01", "2022-03-01", "2024-05-01"]),
                      index=["tracked", "returning", "new", "inactive", "recent"])
    act = pd.DataFrame({
        "customer_id": ["tracked", "returning", "new", "inactive", "recent"],
        "date": pd.to_datetime(["2024-01-10", "2026-02-01", "2025-12-01", "2022-03-01", "2025-10-31"]),
    })
    got = groups.customer_group(first, act, origin)
    assert got.to_dict() == {"tracked": "tracked", "returning": "returning", "new": "new",
                             "inactive": "inactive", "recent": "tracked"}


def test_provider_activity_ignores_external():
    d = pd.DataFrame({
        "customer_id": ["a", "a"], "source": ["internal", "external"],
        "completed_on": pd.to_datetime(["2024-01-05", "2023-06-01"]),
        "schedule_created_at": pd.to_datetime(["2024-01-01 09:00", "2024-01-05 10:00"]),
        "center_id": ["C1", None],
    })
    act = groups.provider_activity(d)
    assert sorted(act.date.dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-01-05"]
