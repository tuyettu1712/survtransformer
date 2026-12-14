import pandas as pd
import pytest

from schedpred import preprocess_prices as pp


def doses(rows):
    cols = ["dose_id", "customer_id", "regimen_id", "dose_no", "disease_list", "source", "completed_on",
            "package_id", "price_source", "list_price", "discount_amount", "patient_pay"]
    df = pd.DataFrame(rows, columns=cols)
    df["completed_on"] = pd.to_datetime(df["completed_on"])
    return df


def priced(i, cust, date, price, pay=None, pkg=None, regimen=7, dose=1, src=None):
    return [f"p{i}", cust, regimen, dose, "Flu", "internal", date, pkg,
            src or ("package_contract" if pkg else "invoice"), price, price - (pay or price), pay or price]


def unpriced(i, cust, date, pkg=None, regimen=7, dose=1):
    return [f"u{i}", cust, regimen, dose, "Flu", "internal", date, pkg, "invoice", None, None, None]


CUT = pd.Timestamp("2026-10-31")


def test_fill_uses_only_other_customers_before_the_dose():
    d = doses([priced(1, "a", "2025-03-01", 100), priced(2, "b", "2025-03-05", 200), priced(3, "c", "2025-03-12", 900),
               priced(4, "u", "2025-03-06", 1000),  # the same customer, in the window: excluded
               unpriced(1, "u", "2025-03-12")])
    out = pp.fill_missing_prices(d, CUT)
    row = out[out.dose_id == "u1"].iloc[0]
    assert row.price_filled and row.price_fill_basis == "regimen_dose_30d" and row.price_fill_n == 2
    assert row.list_price == 150 and row.patient_pay == 150  # mean of 100 and 200; the dose of day 12 is not before


def test_cutoff_date_excludes_later_doses_and_leaves_later_targets():
    d = doses([priced(1, "a", "2025-03-01", 100), priced(2, "b", "2026-01-01", 500), unpriced(1, "u", "2025-03-10"),
               unpriced(2, "v", "2026-01-05")])
    out = pp.fill_missing_prices(d, pd.Timestamp("2025-12-31"))
    assert out.set_index("dose_id").loc["u1", "list_price"] == 100
    assert not out.set_index("dose_id").loc["u2", "price_filled"]  # dated after the cut-off


def test_price_kind_matches_strictly():
    d = doses([priced(1, "a", "2025-03-01", 100), priced(2, "b", "2025-03-02", 5000, pkg="K1"),
               unpriced(1, "u", "2025-03-10"), unpriced(2, "v", "2025-03-10", pkg="K2")])
    out = pp.fill_missing_prices(d, CUT).set_index("dose_id")
    assert out.loc["u1", "list_price"] == 100  # single takes the single price
    assert out.loc["u2", "list_price"] == 5000  # contract takes the contract price


def test_widening_window_and_basis():
    d = doses([priced(1, "a", "2025-01-01", 100), unpriced(1, "u", "2025-03-10")])
    out = pp.fill_missing_prices(d, CUT).set_index("dose_id")
    assert out.loc["u1", "price_fill_basis"] == "regimen_dose_90d"


def test_falls_back_to_regimen_then_disease_and_else_stays_empty():
    d = doses([priced(1, "a", "2025-03-01", 100, regimen=8, dose=2), unpriced(1, "u", "2025-03-10", regimen=8, dose=1),
               unpriced(2, "w", "2025-03-10", regimen=99, dose=1)])
    d.loc[d.dose_id == "u2", "disease_list"] = "Other"
    out = pp.fill_missing_prices(d, CUT).set_index("dose_id")
    assert out.loc["u1", "price_fill_basis"] == "regimen_30d"
    assert not out.loc["u2", "price_filled"] and pd.isna(out.loc["u2", "patient_pay"])


def test_discount_is_list_minus_pay_and_rows_unchanged():
    d = doses([priced(1, "a", "2025-03-01", 100, pay=90), unpriced(1, "u", "2025-03-10")])
    out = pp.fill_missing_prices(d, CUT).set_index("dose_id")
    assert out.loc["u1", "discount_amount"] == 10
    assert len(out) == 2 and not out.loc["p1", "price_filled"] and out.loc["p1", "list_price"] == 100


def test_cutoff_date_is_required():
    with pytest.raises(TypeError):
        pp.fill_missing_prices(doses([unpriced(1, "u", "2025-03-10")]))


def test_summary_counts_by_basis_and_empty():
    d = doses([priced(1, "a", "2025-03-01", 100), unpriced(1, "u", "2025-03-10"), unpriced(2, "w", "2025-03-10", regimen=99)])
    d.loc[d.dose_id == "u2", "disease_list"] = "Other"
    s = pp.price_fill_summary(pp.fill_missing_prices(d, CUT))
    assert set(s.basis) == {"regimen_dose_30d", "still empty"}
