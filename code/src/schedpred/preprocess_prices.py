"""Filling the price of doses given at the provider that have no price (module preprocess).

About 4.5% of the doses given at the provider have no price: 3.84% have no invoice, and some package
doses have an invoice but no contract price. They are real doses and stay in the data. This file fills
their price from other customers' doses, with these rules:

- Only doses dated strictly before the dose to fill, and on or before ``cutoff_date``, are used.
  ``cutoff_date`` is a required argument, so nothing after it can leak into a filled price.
- Only other customers' doses are used.
- The price kind matches strictly: a package (contract) dose takes only contract prices, a single dose
  takes only single prices. A dose with no invoice and no package_id counts as single, provisionally,
  while the data provider checks these doses.
- The key is tried in this order: regimen and dose number over 30, 90 and 365 days; the regimen alone
  over 30 and 365 days; the disease list over 30 and 365 days (config.PRICE_FILL_LEVELS). The first level
  that finds at least one priced dose fills the price with the mean. Otherwise the price stays empty.
- vaccine_id is never filled here.

Added columns: price_filled (true when filled), price_fill_basis (the level used) and price_fill_n (how
many doses the mean uses). All functions are pure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from schedpred import config


def _days(dates: pd.Series) -> np.ndarray:
    """Whole days since 1970-01-01 of a datetime series."""
    return (dates.dt.normalize() - pd.Timestamp("1970-01-01")).dt.days.to_numpy()


def fill_missing_prices(
    dose_history: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    levels: tuple = config.PRICE_FILL_LEVELS,
) -> pd.DataFrame:
    """Fill list_price, discount_amount and patient_pay of doses given at the provider with no price.

    Input: dose_history (columns dose_id, customer_id, regimen_id, dose_no, disease_list, source,
    completed_on, package_id, price_source, list_price, discount_amount, patient_pay); the cut-off date
    (required); the levels to try. Output: a copy with the three prices filled where a level finds priced
    doses of other customers, and the columns price_filled, price_fill_basis, price_fill_n.
    Example: a single flu dose (regimen 457, dose 2) given on 2025-03-12 with no invoice; 266 single doses of
    other customers of that regimen and dose in the 30 days before all have list price 356,000, so it gets
    list_price 356,000, price_fill_basis "regimen_dose_30d" and price_fill_n 266.
    """
    cutoff = pd.Timestamp(cutoff_date).normalize()
    d = dose_history
    when = pd.to_datetime(d["completed_on"]).dt.normalize()
    given = d["source"].eq("internal") & when.notna() & (when <= cutoff) & (when >= config.PRICE_POOL_START)
    has_price = d["patient_pay"].notna() & (pd.to_numeric(d["list_price"], errors="coerce") > 0)
    is_pool = (given & has_price).to_numpy()
    is_target = (given & d["patient_pay"].isna()).to_numpy()

    base = pd.DataFrame({
        "customer_id": d["customer_id"].astype(object).to_numpy(),
        "kind_pool": np.where(d["price_source"].eq("package_contract"), "package", "single"),
        "kind_target": np.where(d["package_id"].notna(), "package", "single"),
        "day": _days(when.fillna(pd.Timestamp("1970-01-01"))),
        "list_price": pd.to_numeric(d["list_price"], errors="coerce").astype(float).to_numpy(),
        "patient_pay": pd.to_numeric(d["patient_pay"], errors="coerce").astype(float).to_numpy(),
        "regimen_id": pd.to_numeric(d["regimen_id"], errors="coerce").astype(float).to_numpy(),
        "dose_no": pd.to_numeric(d["dose_no"], errors="coerce").astype(float).to_numpy(),
        "disease_list": d["disease_list"].astype(object).to_numpy(),
    })
    pool = base[is_pool].rename(columns={"kind_pool": "kind"}).drop(columns="kind_target")
    targets = base[is_target].rename(columns={"kind_target": "kind"}).drop(columns="kind_pool")
    targets = targets.assign(position=np.flatnonzero(is_target))

    fill_list = np.full(len(d), np.nan)
    fill_pay = np.full(len(d), np.nan)
    fill_n = np.zeros(len(d), dtype=np.int64)
    basis = np.full(len(d), None, dtype=object)
    todo = targets
    own = pool[pool["customer_id"].isin(set(targets["customer_id"]))]

    for name, key, window in levels:
        key = list(key)
        if todo.empty:
            break
        p = pool.dropna(subset=key)
        t = todo.dropna(subset=key)
        if p.empty or t.empty:
            continue
        # Integer group id per (key, kind), shared by pool and targets.
        both = pd.concat([p[key + ["kind"]], t[key + ["kind"]]], ignore_index=True)
        gid = both.groupby(key + ["kind"], sort=False).ngroup().to_numpy()
        p = p.assign(gid=gid[:len(p)])
        t = t.assign(gid=gid[len(p):])
        daily = p.groupby(["gid", "day"], sort=True).agg(
            sl=("list_price", "sum"), sp=("patient_pay", "sum"), c=("list_price", "size")).reset_index()
        for col in ("sl", "sp", "c"):
            daily["cum_" + col] = daily.groupby("gid")[col].cumsum()
        daily = daily.sort_values("day")

        def cumulative_at(day_values: np.ndarray) -> pd.DataFrame:
            left = pd.DataFrame({"gid": t["gid"].to_numpy(), "day": day_values, "row": np.arange(len(t))})
            left = left.sort_values("day")
            got = pd.merge_asof(left, daily[["gid", "day", "cum_sl", "cum_sp", "cum_c"]], on="day", by="gid",
                                direction="backward", allow_exact_matches=True)
            return got.sort_values("row")[["cum_sl", "cum_sp", "cum_c"]].fillna(0.0).to_numpy()

        day = t["day"].to_numpy()
        inside = cumulative_at(day - 1) - cumulative_at(day - window - 1)  # doses dated d - window .. d - 1
        # Remove the customer's own doses from the window.
        mine = t.assign(row=np.arange(len(t)))[["row", "customer_id", "kind", "day"] + key].merge(
            own[["customer_id", "kind", "day", "list_price", "patient_pay"] + key].rename(columns={"day": "own_day"}),
            on=["customer_id", "kind"] + key)
        mine = mine[(mine["own_day"] >= mine["day"] - window) & (mine["own_day"] <= mine["day"] - 1)]
        sub = mine.groupby("row").agg(sl=("list_price", "sum"), sp=("patient_pay", "sum"), c=("list_price", "size"))
        for j, col in enumerate(("sl", "sp", "c")):
            inside[sub.index.to_numpy(), j] -= sub[col].to_numpy()
        found = inside[:, 2] > 0
        pos = t["position"].to_numpy()[found]
        fill_list[pos] = inside[found, 0] / inside[found, 2]
        fill_pay[pos] = inside[found, 1] / inside[found, 2]
        fill_n[pos] = inside[found, 2].astype(np.int64)
        basis[pos] = name
        todo = todo[~todo["position"].isin(set(pos))]

    out = d.copy()
    filled = pd.Series(basis != None, index=out.index)  # noqa: E711  (basis holds None where not filled)
    for col, values in (("list_price", fill_list), ("patient_pay", fill_pay)):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Float64")
        out.loc[filled, col] = out.loc[filled, col].fillna(pd.Series(values, index=out.index)[filled])
    out["discount_amount"] = pd.to_numeric(out["discount_amount"], errors="coerce").astype("Float64")
    spread = (out["list_price"] - out["patient_pay"]).astype("Float64")
    out.loc[filled, "discount_amount"] = out.loc[filled, "discount_amount"].fillna(spread[filled])
    out["price_filled"] = filled.astype(bool)
    out["price_fill_basis"] = pd.Series(basis, index=out.index).astype("string")
    out["price_fill_n"] = pd.Series(np.where(filled, fill_n, 0), index=out.index).astype("Int64").mask(~filled)
    return out


def price_fill_summary(dose_history: pd.DataFrame) -> pd.DataFrame:
    """Count the filled doses by basis and by year, and the doses that stay without a price.

    Input: the output of fill_missing_prices (with price_filled and price_fill_basis).
    Output: a table with columns basis (a level name, or "still empty"), year of completed_on and doses.
    Example: one row ("regimen_dose_30d", 2025, 40,000).
    """
    given = dose_history["source"].eq("internal") & dose_history["completed_on"].notna()
    empty = given & dose_history["patient_pay"].isna()
    filled = dose_history["price_filled"].astype(bool)
    basis = dose_history["price_fill_basis"].astype(object).where(filled, "still empty")
    rows = pd.DataFrame({"basis": basis[filled | empty], "year": dose_history.loc[filled | empty, "completed_on"].dt.year})
    return rows.groupby(["basis", "year"]).size().rename("doses").reset_index()
