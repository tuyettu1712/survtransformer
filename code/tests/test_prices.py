import pandas as pd

from schedpred import prices, synth


def test_price_missing_flag():
    d = pd.DataFrame({"price_source": ["contract", "none", "invoice_date", None],
                      "list_price": [100.0, None, None, 50.0]})
    assert prices.price_missing(d).tolist() == [False, True, True, True]


def test_unpriced_doses_are_kept(synthetic):
    d = synthetic["dose_history"]
    given = d[(d.source == "internal") & d.completed_on.notna()]
    missing = prices.price_missing(given)
    assert 0 < missing.mean() < 0.1  # some unmatched prices, still in the data


def test_promotion_weeks_have_deeper_discounts(synthetic):
    level = prices.weekly_promotion_level(synthetic["weekly_doses"], by=("week_start",))
    promo = level.week_start.isin(synth.PROMO_WEEKS)
    assert level.loc[promo, "discount_rate"].mean() > 1.2 * level.loc[~promo, "discount_rate"].mean()
