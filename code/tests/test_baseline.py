import numpy as np
import pandas as pd
import pytest

from schedpred import baseline as bl
from schedpred import preprocess_baseline as pb

ORIGIN = pd.Timestamp("2025-10-31")


def _calendar():
    # two Tet cycles: Tet 2025-01-29 (cycle 2025, week of Monday 2025-01-27 is offset 0) and Tet 2026-02-17
    w25 = pd.date_range("2025-01-06", periods=40, freq="7D")
    w26 = pd.date_range("2026-01-26", periods=3, freq="7D")  # Tet 2026-02-17 is in the week of 2026-02-16
    cal = [(w, i - 3, pd.Timestamp("2025-01-29")) for i, w in enumerate(w25)]
    cal += [(w, i - 3 + 4, pd.Timestamp("2026-02-17")) for i, w in enumerate(w26)]
    return pd.DataFrame(cal, columns=["week_start", "weeks_to_tet", "tet_date"])


def test_top_down_takes_the_week_with_the_same_offset_from_tet():
    cal = _calendar()
    totals = pd.DataFrame({"disease": "flu", "week_start": pd.to_datetime(["2025-02-03"]), "doses": [1200.0]})
    # offset of 2025-02-03 in cycle 2025 is +1; in cycle 2026 the week of 2026-02-23 is +1 (week of Tet is 0)
    week = cal[(cal.tet_date.dt.year == 2026) & (cal.weeks_to_tet == 1)].week_start.iloc[0]
    out = bl.top_down_forecast(totals, cal, [week], ORIGIN)
    assert out.forecast.iloc[0] == 1200.0 and out.reference_week_start.iloc[0] == pd.Timestamp("2025-02-03")


def test_top_down_steps_back_when_the_reference_week_ends_after_the_origin():
    cal = _calendar()
    totals = pd.DataFrame({"disease": "flu", "week_start": pd.to_datetime(["2025-02-03"]), "doses": [1200.0]})
    # the week of 2025-10-27 (offset +39) ends on 2025-11-02, after the origin: no earlier cycle exists, so an error
    late = cal[(cal.tet_date.dt.year == 2025)].week_start.iloc[-1]
    target = pd.DataFrame({"week_start": [pd.Timestamp("2026-10-26")], "weeks_to_tet": [late and 39],
                           "tet_date": [pd.Timestamp("2026-02-17")]})
    with pytest.raises(ValueError):
        bl.top_down_forecast(totals, pd.concat([cal, target], ignore_index=True), [pd.Timestamp("2026-10-26")], ORIGIN)


def _bottom_up_inputs():
    spells = pd.DataFrame({"customer_id": ["A", "B"], "spell_id": ["A#t", "B#t"], "split": "test", "sample_weight": 14.38,
                           "days_waited_at_origin": [20, 5]})
    cust = pd.DataFrame({"customer_id": ["A", "B"], "birth_date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
                         "first_package_date": pd.to_datetime([None, None]), "first_single_date": pd.to_datetime([None, None])})
    cand = pd.DataFrame({"spell_id": ["A#t", "B#t"], "candidate_id": ["A#1", "B#1"], "disease": ["flu", "flu"],
                         "regimen_id": [1, 1], "dose_no": [2, 2], "candidate_kind": "series_in_progress", "has_open_planned_dose": 0,
                         "due_date": pd.to_datetime(["2025-11-10", None]), "days_until_due_date": [30, pd.NA],
                         "is_interval_missing": [False, True]})
    rates = pd.DataFrame({"regimen_id": [1], "dose_no": [2], "age_bin": ["9-12m"], "customer_type": ["none"], "n": [100],
                          "rate": [0.8], "level": ["group"]})
    grid = pb.DELAY_GRID
    not_given = np.where(grid < 0, 1.0, np.where(grid < 10, 1.0 - 0.8 * (grid + 1) / 11, 0.2))
    curves = pd.DataFrame({"regimen_id": pd.NA, "dose_no": pd.NA, "offset_day": grid, "not_given": not_given, "n": 100})
    return cand, spells, cust, rates, curves, np.full(731, 0.002)


def test_bottom_up_hazards_dose_probs_and_counts():
    cand, spells, cust, rates, curves, fb = _bottom_up_inputs()
    pred, counts = bl.bottom_up_predict(cand, spells, cust, rates, curves, fb, ORIGIN)
    assert counts == {"n_customers": 2, "n_fallback_customers": 1, "n_candidates_without_due_date": 1}
    a, b = list(pred.customer_ids).index("A"), list(pred.customer_ids).index("B")
    assert (pred.hazards[:, 730] == 1.0).all()
    assert pred.hazards[a, :29].max() == 0.0          # nothing before the dose is due (day 30 from the last visit)
    assert pred.hazards[a, 29:40].min() > 0.0          # mass around the due day
    assert pred.hazards[a, 400:700].max() == 0.0       # the 20% that never complete stay without a visit
    assert (pred.hazards[b, :730] == 0.002).all()      # customer without a dated candidate: pooled hazard
    assert set(pred.dose_probs.prob) == {0.8}          # B keeps its dose probability (falls back to the group rate)
    assert pred.survival()[a, 729] == pytest.approx(0.2, abs=1e-6)


def test_write_baseline_run_format(tmp_path):
    cand, spells, cust, rates, curves, fb = _bottom_up_inputs()
    pred, _ = bl.bottom_up_predict(cand, spells, cust, rates, curves, fb, ORIGIN)
    paths = bl.write_baseline_run(tmp_path, "bottom_up", pred, pd.DataFrame({"disease": ["flu"], "doses": [1.0]}), ORIGIN, np.array([20, 5]))
    nv = pd.read_parquet(paths["next_visit"])
    assert list(nv.columns[:5]) == ["model", "customer_id", "origin", "chain_step", "days_waited_at_origin"]
    assert "hazard_001" in nv.columns and "hazard_731" in nv.columns and len(nv) == 2
    assert set(pd.read_parquet(paths["dose_probs"]).columns) >= {"candidate_id", "disease", "prob", "predicted"}


def test_top_down_uses_the_cycle_before_when_the_nearest_reference_ends_after_the_origin():
    # cycle 2025 has a week at offset +40 starting 2025-11-03 (ends after the origin); cycle 2024 has offset +40 too
    c24 = pd.DataFrame({"week_start": [pd.Timestamp("2024-11-04")], "weeks_to_tet": [40], "tet_date": [pd.Timestamp("2024-02-10")]})
    c25 = pd.DataFrame({"week_start": [pd.Timestamp("2025-11-03")], "weeks_to_tet": [40], "tet_date": [pd.Timestamp("2025-01-29")]})
    c26 = pd.DataFrame({"week_start": [pd.Timestamp("2026-11-02")], "weeks_to_tet": [40], "tet_date": [pd.Timestamp("2026-02-17")]})
    totals = pd.DataFrame({"disease": "flu", "week_start": [pd.Timestamp("2024-11-04")], "doses": [77.0]})
    out = bl.top_down_forecast(totals, pd.concat([c24, c25, c26], ignore_index=True), [pd.Timestamp("2026-11-02")], ORIGIN)
    assert out.reference_week_start.iloc[0] == pd.Timestamp("2024-11-04") and out.forecast.iloc[0] == 77.0


def test_customer_type_is_taken_at_the_due_date_but_never_after_the_origin():
    cust = pd.DataFrame({"customer_id": ["A", "B"], "birth_date": pd.to_datetime(["2025-01-01"] * 2),
                         "first_package_date": pd.to_datetime(["2025-12-01", "2025-09-01"]), "first_single_date": pd.to_datetime([None, None])})
    spells = pd.DataFrame({"spell_id": ["sA", "sB"], "customer_id": ["A", "B"], "start_date": pd.to_datetime(["2025-10-01"] * 2)})
    cand = pd.DataFrame({"spell_id": ["sA", "sB"], "candidate_id": ["a", "b"], "due_date": pd.to_datetime(["2026-02-01", "2025-10-15"])})
    out = bl._candidate_frame(cand, spells, cust, ORIGIN).set_index("customer_id")
    # A buys a package on 2025-12-01, after the origin: still "none" at the due date 2026-02-01 because the type is read at min(due, origin)
    assert out.loc["A", "customer_type"] == "none" and out.loc["B", "customer_type"] == "package"


def test_baseline_thresholds_use_held_out_customers_and_the_shared_rule():
    n = 600
    ids = [f"c{i:04d}" for i in range(n)]
    rng = np.random.default_rng(0)
    spells = pd.DataFrame({"spell_id": [f"s{i}" for i in range(n)], "customer_id": ids, "split": "train", "event": 1,
                           "start_date": pd.to_datetime("2024-01-01"), "end_date": pd.to_datetime("2024-02-01"), "sample_weight": 1.0})
    rows = []
    for i in range(n):
        given = rng.random() < 0.6
        rows.append((f"s{i}", f"{ids[i]}#1", "flu", 1, 2, pd.Timestamp("2024-01-20"), int(given)))
        rows.append((f"s{i}", f"{ids[i]}#2", "hep", 1, 3, pd.Timestamp("2024-01-20"), int(not given)))
    cand = pd.DataFrame(rows, columns=["spell_id", "candidate_id", "disease", "regimen_id", "dose_no", "due_date", "is_given_at_next_visit"])
    cust = pd.DataFrame({"customer_id": ids, "birth_date": pd.to_datetime("2023-06-01"),
                         "first_package_date": pd.to_datetime(None), "first_single_date": pd.to_datetime(None)})
    thresholds, table = bl.baseline_thresholds(cand, spells, cust, ORIGIN, pd.Timestamp("2023-11-01"))
    assert "all" in thresholds and 0.0 < thresholds["all"] <= 0.99
    assert set(table.columns) >= {"age_bin", "n_positive_doses", "n_customers", "threshold", "uses_common_threshold"}
    assert table.n_customers.sum() < n  # only the held-out customers (about 15%) are used


def test_new_customers_of_a_week_come_from_the_same_month_of_the_previous_year():
    counts = pd.DataFrame({"year": [2024, 2025, 2025, 2025], "month": [3, 3, 3, 4], "age_bin": ["0-3m", "0-3m", "3-6m", "0-3m"],
                           "kind": "first_time", "n": [900, 300, 62, 500]})
    out = bl.new_customers_same_period_last_year(counts, pd.Timestamp("2026-03-09"))
    assert out["0-3m"] == pytest.approx(300 * 7 / 31) and out["3-6m"] == pytest.approx(62 * 7 / 31)  # March 2025 only, not March 2024
    april = bl.new_customers_same_period_last_year(counts, pd.Timestamp("2026-04-06"))
    assert april["0-3m"] == pytest.approx(500 * 7 / 30)


def _rows_of_customers(tables, ids):
    """The tables as evaluation.load_tables reads them with customer_ids: the rows of those customers only."""
    part = dict(tables)
    for name in ("customer", "dose_history", "visits", "spells"):
        part[name] = tables[name][tables[name].customer_id.isin(ids)].reset_index(drop=True)
    part["candidates"] = tables["candidates"][tables["candidates"].spell_id.isin(part["spells"].spell_id)].reset_index(drop=True)
    return part


def test_the_bottom_up_baseline_run_on_groups_of_customers_equals_the_run_on_every_customer(synthetic, tmp_path):
    from schedpred import config, preprocess_inputs as pi

    origin, train_start, data_end = config.FORECAST_ORIGIN, config.TRAIN_START, config.DATA_END
    tables = {**synthetic, **pi.build_all(synthetic, origin, train_start, data_end)}
    whole = bl.run_baselines(tables, tmp_path, origin, train_start, data_end, "whole")
    ids = sorted(tables["customer"].customer_id.unique())
    parts = [_rows_of_customers(tables, set(g)) for g in np.array_split(np.array(ids, dtype=object), 3)]
    est = bl.combine_estimates([bl.part_estimates(p, origin, train_start) for p in parts], tables["spells"], origin)
    assert est["thresholds"] == pytest.approx(whole["thresholds"])
    pd.testing.assert_frame_equal(est["rates"], whole["rates"], check_exact=False, rtol=1e-12)
    pd.testing.assert_frame_equal(est["curves"], whole["curves"], check_exact=False, rtol=1e-12)
    np.testing.assert_array_equal(est["fallback_hazard"], whole["fallback_hazard"])
    out = [bl.part_predictions(p, est, origin, data_end) for p in parts]
    split_ids = np.concatenate([o["prediction"].customer_ids for o in out])
    split_hazards = np.concatenate([o["prediction"].hazards for o in out])
    assert sorted(split_ids) == sorted(whole["prediction"].customer_ids) and len(split_ids) > 50
    row = pd.Series(np.arange(len(split_ids)), index=split_ids)
    np.testing.assert_allclose(split_hazards[row.loc[whole["prediction"].customer_ids].to_numpy()], whole["prediction"].hazards, rtol=0, atol=1e-12)
    key = ["customer_id", "candidate_id"]
    split_probs = pd.concat([o["prediction"].dose_probs for o in out]).sort_values(key).reset_index(drop=True)
    whole_probs = whole["prediction"].dose_probs.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(split_probs, whole_probs, check_exact=False, rtol=1e-12)
    assert sum(o["counts"]["n_customers"] for o in out) == whole["counts"]["n_customers"]
    assert sum(o["counts"]["n_fallback_customers"] for o in out) == whole["counts"]["n_fallback_customers"]
    demand = bl.combine_demand([o["component_1"] for o in out], [o["at_risk"] for o in out], est, tables["regimen"],
                               bl.forecast_weeks(origin, data_end), float(tables.get("sample_scale", 1.0)))
    assert demand.doses.sum() > 0
    pd.testing.assert_frame_equal(demand, whole["bottom_up_demand"], check_exact=False, rtol=1e-9)
    assert est["totals"]["n_doses"] == whole["counts"]["n_doses"]
    assert est["totals"]["n_without_due_date"] == whole["counts"]["n_without_due_date"]


def test_a_held_out_customer_is_grouped_by_age_at_the_start_of_the_held_out_spell():
    spells = pd.DataFrame({"spell_id": ["s1"], "customer_id": ["c1"], "split": "train", "event": 1, "sample_weight": 1.0,
                           "start_date": pd.to_datetime(["2024-05-10"]), "end_date": pd.to_datetime(["2024-06-01"])})
    cand = pd.DataFrame({"spell_id": ["s1", "s1"], "candidate_id": ["c1#1", "c1#2"], "disease": ["flu", "hpv"], "regimen_id": [1, 2],
                         "dose_no": [2, 1], "due_date": pd.to_datetime(["2018-06-20", "2027-06-15"]), "is_given_at_next_visit": [1, 0]})
    cust = pd.DataFrame({"customer_id": ["c1"], "birth_date": pd.to_datetime(["2018-03-01"]),
                         "first_package_date": pd.to_datetime([None]), "first_single_date": pd.to_datetime([None])})
    original = bl._held_out_ids
    try:
        bl._held_out_ids = lambda spells, origin: {"c1"}  # hold this one customer out
        c, ended = bl.held_out_candidates(cand, spells, cust, ORIGIN)
    finally:
        bl._held_out_ids = original
    assert list(c.age_bin) == ["3-4m", "6-15y"]  # age at the due date of each candidate, for the completion rates
    assert list(ended.age_bin) == ["6-15y"]  # age at the start of the held-out spell (6 years 2 months)
    rates = pd.DataFrame({"regimen_id": [1, 2], "dose_no": [2, 1], "age_bin": ["3-4m", "6-15y"], "customer_type": ["none", "none"],
                          "n": [100, 100], "rate": [0.9, 0.2], "level": ["group", "group"]})
    _thresholds, table = bl.thresholds_from_held_out(c, ended, rates)
    assert list(table.age_bin) == ["6-15y"]
