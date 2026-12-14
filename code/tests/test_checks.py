import pandas as pd

from schedpred import checks


def _levels(report):
    return {(c.table, c.name): c.level for c in report.checks}


def test_synthetic_data_has_no_errors(synthetic):
    report = checks.quality_report(synthetic)
    assert report.errors == [], report.to_text()


def test_detects_weight_mismatch(synthetic):
    tables = dict(synthetic)
    cust = tables["customer"].copy()
    cust.loc[0, "sample_weight"] = cust.loc[0, "sample_weight"] + 5
    tables["customer"] = cust
    lv = _levels(checks.quality_report(tables))
    assert lv[("customer", "sum(sample_weight) = sum(N_h)")] == "error"
    assert lv[("customer", "sample_weight = weight of its stratum")] == "error"


def test_detects_duplicate_keys_and_unknown_source(synthetic):
    tables = dict(synthetic)
    d = tables["dose_history"].copy()
    d = pd.concat([d, d.iloc[[0]]], ignore_index=True)
    d.loc[1, "source"] = "elsewhere"
    tables["dose_history"] = d
    lv = _levels(checks.quality_report(tables))
    assert lv[("dose_history", "unique key dose_id")] == "error"
    assert any(k[0] == "dose_history" and k[1].startswith("source values") and v == "error" for k, v in lv.items())


def test_report_text_renders(synthetic):
    text = checks.quality_report(synthetic).to_text()
    assert "Row counts" in text and "sum(sample_weight) = sum(N_h)" in text


def test_detects_unknown_center_and_regimen_dose(synthetic):
    tables = dict(synthetic)
    d = tables["dose_history"].copy()
    d.loc[0, "center_id"] = "C999"
    d.loc[1, "dose_no"] = 9
    tables["dose_history"] = d
    lv = _levels(checks.quality_report(tables))
    assert lv[("dose_history", "center_id found in center table")] == "error"
    assert lv[("dose_history", "(regimen_id, dose_no) found in B_4")] == "error"


def test_flags_dose_center_meaning(synthetic):
    lv = _levels(checks.quality_report(synthetic))
    assert lv[("dose_history", "regions use injection_center_id (8l)")] == "info"
