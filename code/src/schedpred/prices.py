"""Price and promotion helpers (project rules 8n). Filling of missing prices lives in preprocess_prices.py.

Leakage rule: the discount of the dose being predicted is known only if the customer comes, so
it is never a feature for that dose. Allowed: discounts the customer received on earlier doses,
and the weekly promotion level per vaccine from B_7.
"""

from __future__ import annotations

import pandas as pd


def price_missing(dose_history: pd.DataFrame) -> pd.Series:
    """True where the dose has no known price (price_source = none or no list_price).

    Such doses are never dropped: the dose happened, only its price is unknown.
    """
    priced = dose_history.price_source.isin(["contract", "invoice_session", "invoice_date"]).fillna(False)
    return ~priced | dose_history.list_price.isna()


def weekly_promotion_level(weekly_doses: pd.DataFrame, by: tuple[str, ...] = ("week_start", "vaccine_id")) -> pd.DataFrame:
    """Share of doses discounted and average discount rate per week x vaccine, from B_7 (population)."""
    g = weekly_doses.groupby(list(by), dropna=False)[["doses", "doses_discounted", "discount_total",
                                                       "list_price_total"]].sum()
    g["share_discounted"] = g.doses_discounted / g.doses
    g["discount_rate"] = (g.discount_total / g.list_price_total.where(g.list_price_total > 0)).astype("Float64")
    return g.reset_index()
