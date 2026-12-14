import numpy as np
import pandas as pd
import pytest

from schedpred import due_dates_products as dp

T = pd.Timestamp


def test_a_series_dose_is_one_dose_with_the_mean_probability():
    probs = [0.9, 0.9, 0.85, 0.6, 0.5, 0.4]
    dp_in = pd.DataFrame({"customer_id": "k1", "candidate_id": [f"k1#d{i}" for i in range(6)],
                          "disease": [f"d{i}" for i in range(6)], "prob": probs})
    cand = pd.DataFrame({"candidate_id": dp_in.candidate_id, "candidate_kind": "series_in_progress",
                         "reference_dose_id": "p1#2", "regimen_id": 8, "product_id": 80})
    out = dp.combine_diseases_into_doses(dp_in, cand, 0.5)
    assert len(out) == 1  # one 6-in-1 vial is one dose, not six
    row = out.iloc[0]
    assert row.prob == pytest.approx(np.mean(probs)) and row.is_predicted and len(row.diseases) == 6


def test_a_series_dose_below_the_threshold_is_not_predicted():
    dp_in = pd.DataFrame({"customer_id": "k1", "candidate_id": ["k1#a", "k1#b"], "disease": ["a", "b"], "prob": [0.6, 0.1]})
    cand = pd.DataFrame({"candidate_id": ["k1#a", "k1#b"], "candidate_kind": "series_in_progress",
                         "reference_dose_id": "p1#2", "regimen_id": 8, "product_id": 80})
    out = dp.combine_diseases_into_doses(dp_in, cand, 0.5)
    assert len(out) == 1 and not out.iloc[0].is_predicted


def test_new_starts_go_to_the_product_with_the_largest_share_and_diseases_of_one_product_are_one_dose():
    dp_in = pd.DataFrame({"customer_id": "k1", "candidate_id": ["k1#a", "k1#b", "k1#c"], "disease": ["a", "b", "c"],
                          "prob": [0.8, 0.7, 0.1]})
    cand = pd.DataFrame({"candidate_id": dp_in.candidate_id, "candidate_kind": "new_disease",
                         "reference_dose_id": ["k1#new#1", "k1#new#2", "k1#new#3"], "regimen_id": [1, 2, 3],
                         "product_id": [10, 20, 30], "age_bin": "0-1y"})
    shares = pd.DataFrame({"disease": ["a", "a", "b", "c"], "age_bin": "0-1y", "vaccine_id": [7, 8, 7, 9],
                           "share": [0.7, 0.3, 1.0, 1.0]})
    out = dp.combine_diseases_into_doses(dp_in, cand, 0.5, shares)
    predicted = out[out.is_predicted]
    assert len(predicted) == 1 and predicted.iloc[0].product_id == 7 and predicted.iloc[0].diseases == ("a", "b")
    assert len(out) == 2  # the predicted dose and the unpredicted disease c


ORIGIN = T("2025-10-31")


def _doses(rows):
    return pd.DataFrame([{"customer_id": c, "source": "internal", "completed_on": T(d), "vaccine_id": v, "regimen_id": r,
                          "dose_no": 1} for c, d, v, r in rows])


def _reg(extra=()):
    rows = [(1, 10, "2024-01-01")] + list(extra)
    return pd.DataFrame({"regimen_id": [r for r, _, _ in rows], "product_id": [p for _, p, _ in rows], "disease_list": "D",
                         "launch_date": pd.to_datetime([d for _, _, d in rows])})


def _world(rows):
    """The dose table and a customer table in which every customer was 150 days old at the dose (age group 4-6m)."""
    d = _doses(rows)
    cust = pd.DataFrame({"customer_id": d.customer_id, "birth_date": d.completed_on.dt.normalize() - pd.Timedelta(days=150)})
    return d, cust.drop_duplicates("customer_id")


def _real(month, n_a, n_b, start=0):
    """n_a doses of product 10 and n_b of product 20 on the 15th of the month."""
    return [(f"k{start + i}", f"{month}-15", 10, 1) for i in range(n_a)] + \
           [(f"k{start + n_a + i}", f"{month}-16", 20, 2) for i in range(n_b)]


def _predicted(**by_month):
    rows = []
    for m, (a, b) in by_month.items():
        rows += [{"month": T(f"{m[1:5]}-{m[5:7]}-01"), "disease": "D", "age_bin": "4-6m", "vaccine_id": v, "n_doses": n}
                 for v, n in ((10, a), (20, b)) if n]
    return pd.DataFrame(rows)


def _share(out, vid):
    return float(out[out.vaccine_id == vid].share.iloc[0])


def test_november_2025_uses_the_real_doses_of_august_to_october():
    reg = _reg([(2, 20, "2024-01-01")])
    rows = _real("2025-08", 9, 1) + _real("2025-09", 1, 1, 20) + _real("2025-10", 5, 5, 40) + _real("2025-11", 0, 50, 60)
    d, c = _world(rows)
    s = dp.product_shares(d, reg, c, T("2025-11-10"), ORIGIN)
    assert (s.months_predicted == 0).all() and (s.months_real == 3).all()
    # mean of the monthly shares: (0.9 + 0.5 + 0.5) / 3; the real doses of November (after the origin) are never used
    assert _share(s, 10) == pytest.approx((0.9 + 0.5 + 0.5) / 3) and _share(s, 20) == pytest.approx((0.1 + 0.5 + 0.5) / 3)


def test_january_2026_uses_october_real_and_november_december_predicted():
    reg = _reg([(2, 20, "2024-01-01")])
    rows = _real("2025-10", 5, 5) + _real("2025-11", 0, 90, 20) + _real("2025-12", 0, 90, 110)  # real doses after the origin
    pred = _predicted(m202511=(8, 2), m202512=(6, 4))
    d, c = _world(rows)
    s = dp.product_shares(d, reg, c, T("2026-01-05"), ORIGIN, pred)
    assert (s.months_real == 1).all() and (s.months_predicted == 2).all()
    assert _share(s, 10) == pytest.approx((0.5 + 0.8 + 0.6) / 3)


def test_march_2026_uses_only_predicted_doses_and_a_missing_month_is_an_error():
    reg = _reg([(2, 20, "2024-01-01")])
    pred = _predicted(m202512=(5, 5), m202601=(7, 3), m202602=(9, 1))
    d, c = _world(_real("2025-10", 3, 3))
    s = dp.product_shares(d, reg, c, T("2026-03-01"), ORIGIN, pred)
    assert (s.months_real == 0).all() and _share(s, 10) == pytest.approx((0.5 + 0.7 + 0.9) / 3)
    with pytest.raises(ValueError):
        dp.product_shares(d, reg, c, T("2026-04-01"), ORIGIN, pred)  # no predicted March


def test_a_new_product_counts_with_its_borrowed_share_before_its_launch():
    # product 10 launched in 2024-01 and took 3 of the 20 new starts of its first three months: borrowed share 0.15
    early = [(f"k{i}", "2024-01-15", 10, 1) for i in range(3)] + [(f"k{i}", "2024-01-20", 99, 3) for i in range(3, 20)]
    reg = _reg([(2, 20, "2026-07-01")])
    reg = pd.concat([reg, pd.DataFrame({"regimen_id": [3], "product_id": [99], "disease_list": "D", "launch_date": [T("2023-06-01")]})])
    reg.loc[reg.regimen_id == 1, "launch_date"] = T("2024-01-01")
    pred = _predicted(m202603=(10, 0), m202604=(10, 0), m202605=(10, 0), m202606=(10, 0), m202607=(6, 4), m202608=(5, 5), m202609=(5, 5))
    d, cust = _world(early)
    # July: the window April to June is before the launch of product 20, which borrows a share of 0.15
    july = dp.product_shares(d, reg, cust, T("2026-07-01"), ORIGIN, pred)
    assert _share(july, 20) == pytest.approx(0.15) and (july.months_borrowed[july.vaccine_id == 20] == 3).all()
    # August: May and June borrowed (0.15 each), July predicted 0.4
    august = dp.product_shares(d, reg, cust, T("2026-08-01"), ORIGIN, pred)
    assert _share(august, 20) == pytest.approx((0.15 + 0.15 + 0.4) / 3)
    # October: only predicted shares (July 0.4, August 0.5, September 0.5)
    october = dp.product_shares(d, reg, cust, T("2026-10-01"), ORIGIN, pred)
    assert (october.months_borrowed == 0).all() and _share(october, 20) == pytest.approx((0.4 + 0.5 + 0.5) / 3)
    # a product launched after the prediction month is not offered
    june = dp.product_shares(d, reg, cust, T("2026-06-01"), ORIGIN, pred)
    assert 20 not in set(june.vaccine_id.dropna().astype(int))
