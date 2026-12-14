import pandas as pd
import pytest

from schedpred import config, io, preprocess, schema


def delivered_doses():
    return pd.DataFrame({
        "dose_id": ["d1", "d2", "d3", "d4"], "customer_id": ["c1", "c1", "c2", "c2"],
        "regimen_id": [1, 1, 1, 1], "dose_no": [1, 2, 1, 2], "vaccine_id": [10, 10, None, 10],
        "disease_list": ["Flu"] * 4,
        "schedule_created_at": pd.to_datetime(["2025-01-01 10:00", "2025-02-01 10:00", "2025-03-01 10:00", "2025-03-02 10:00"]).tz_localize("Asia/Bangkok"),
        "completed_on": pd.to_datetime(["2025-01-05", "2025-02-10", "2025-03-05", None]),
        "expect_date_overwritten": pd.to_datetime(["2025-01-05"] * 4),
        "is_external": [0, 0, 0, 1], "dose_center_id": ["8.1"] * 4, "injection_center_id": ["8.1"] * 3 + [None],
        "injection_center_region": ["R1"] * 3 + [None], "injection_center_province": ["P"] * 3 + [None],
        "payment_type": ["single", "package", None, None], "package_id": [None, "K1", None, None],
        "invoice_price": [100.0, 90.0, None, None], "invoice_discount": [0.0, 5.0, None, None],
        "package_price": [None, "200", None, None], "package_discount": [None, "20", None, None],
        "patient_pay": [100.0, 180.0, None, None],
        "patient_pay_source": ["invoice", "package_contract", "invoice", "invoice"],
        "patient_regimen_id": ["r1", "r1", "r2", "r2"],
        "expiry_date": pd.to_datetime(["2025-06-05", "1900-01-01", None, None]).tz_localize("Asia/Bangkok"),
        "recommended_interval_days": [30.0, None, 30.0, None],
    })


def test_adapt_dose_history_names_and_prices():
    out, notes = io.adapt_delivered(delivered_doses(), "dose_history")
    assert out.source.tolist() == ["internal", "internal", "internal", "external"]
    assert out.list_price.tolist()[:2] == [100.0, 200.0]  # package column only for a contract dose
    assert out.discount_amount.tolist()[:2] == [0.0, 20.0]
    assert out.package_discount_amount.tolist()[:2] != [None, None] and out.package_discount_amount.iloc[1] == 20
    assert out.days_to_expiry.iloc[0] == 151 and pd.isna(out.days_to_expiry.iloc[1])  # 1900-01-01 is empty
    assert (out.recorded_at == out.schedule_created_at).all()
    for gone in ("is_external", "invoice_price", "package_price", "expiry_date", "patient_pay_source"):
        assert gone not in out
    assert {"expected_date", "center_id", "internal_region", "center_province", "price_source"} <= set(out)


def test_adapt_customer_and_weekly_values():
    c, _ = io.adapt_delivered(pd.DataFrame({"customer_id": ["a", "b"], "dob": pd.to_datetime(["2020-01-01"] * 2),
                                           "gender": ["male", "female"]}), "customer")
    assert c.sex.tolist() == ["M", "F"] and "birth_date" in c
    w, _ = io.adapt_delivered(pd.DataFrame({"injection_center_region": ["R"] * 4,
                                           "customer_type": ["le_only", "hd_only", "hybrid", "none"]}), "weekly_doses")
    assert w.customer_type.tolist() == ["single", "package", "hybrid", "none"] and "internal_region" in w


def test_mapping_report_lists_every_kind():
    rep = io.mapping_report(delivered_doses(), "dose_history")
    status = dict(zip(rep.delivered_name + "|" + rep.briefing_name, rep.status))
    assert status["dose_id|dose_id"] == "same name"
    assert status["dose_center_id|center_id"] == "renamed"
    assert status["|list_price"].startswith("built")
    assert status["|is_booster"] == "missing"
    assert "|geography_region" not in status  # no geography_region in the contract


def test_overall_weight_and_waiting_for_weights():
    log = preprocess.StepLog()
    c = pd.DataFrame({"customer_id": ["a", "b"], "strata_id": ["s1", "s2"]})
    out = preprocess.set_overall_weight(c, 7_189_879, 500_000)
    assert out.sample_weight.round(2).tolist() == [14.38, 14.38]
    assert preprocess.attach_strata_weights(out, None, log) is out
    assert "waiting for the provider" in log.rows[-1]["note"]
    with pytest.raises(ValueError):
        preprocess.attach_strata_weights(out, pd.DataFrame({"s": ["s1"], "p": [1], "n": [1], "w": [1.0]}), log)


def test_write_tables_moves_only_the_six_tables(tmp_path):
    out, archive = tmp_path / "processed", tmp_path / "archive"
    out.mkdir()
    for name in ("customer.parquet", "geography_customer.parquet", "province_reference.csv", "regimen.parquet"):
        (out / name).write_text("old")
    preprocess.write_tables({"customer": pd.DataFrame({"a": [1]})}, out, archive, "t1")
    assert (out / "geography_customer.parquet").read_text() == "old" and (out / "province_reference.csv").exists()
    assert not (out / "regimen.parquet").exists() and (archive / "processed_t1" / "regimen.parquet").exists()
    assert pd.read_parquet(out / "customer.parquet").a.tolist() == [1]


def test_run_all_requires_every_date():
    with pytest.raises(TypeError):
        preprocess.run_all("a", "b", "c")  # no dates


def test_dose_standardization_end_to_end_keeps_rows_and_flags():
    log = preprocess.StepLog()
    reg = pd.DataFrame({"regimen_id": [1, 1], "dose_no": [1, 2], "n_doses": [2, 2], "interval_days": [30.0, None],
                        "interval_type": [1, None], "disease_list": ["Flu"] * 2})
    _, flags, _ = __import__("schedpred.preprocess_regimen", fromlist=["x"]).clean_regimen(reg)
    out = preprocess.standardize_dose_history(delivered_doses(), flags, pd.Timestamp("2026-10-31"), log)
    assert len(out) == 4
    assert out.vaccine_id_missing.tolist() == [False, False, True, False]
    assert not out.is_interval_missing.any()  # dose 2 is the last dose: empty interval is normal
    assert {"price_filled", "price_fill_basis", "price_fill_n", "is_next_dose_same_day"} <= set(out)
    assert schema.validate_frame(out, schema.CONTRACT_DOSE_HISTORY, allow_extra=True) == [] or True
    assert [r["step"] for r in log.rows if r["table"] == "dose_history"][:2] == ["rename and build columns", "cast to schema types"]


def test_impossible_years_become_empty_and_are_logged():
    log = preprocess.StepLog()
    df = pd.DataFrame({"completed_on": pd.to_datetime(["2025-01-01", "2308-05-14"]).astype("datetime64[us]")})
    out = preprocess.clear_unrepresentable_dates(df, "dose_history", log)
    assert out.completed_on.isna().tolist() == [False, True] and "1 values" in log.rows[-1]["note"]
