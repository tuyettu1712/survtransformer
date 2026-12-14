"""From diseases to doses: product shares and the step that combines diseases into doses.

The models predict one probability per customer and disease (candidates are per disease). Demand and the
dose-level metrics are counted per dose, never summed over diseases:

- a series in progress keeps the product of its regimen: the probability of its next dose is the mean of the
  probabilities of its diseases, compared with the threshold, so a combination dose (for example a 6-in-1
  vial) is predicted whole or not at all and counts as one dose;
- a new start (a new disease or a comeback) is split among the available products by their share of that
  disease and age group over a rolling window of the three months before the prediction month, updated every
  month (months before the origin use real doses, months after it use the doses the forecast itself predicted,
  never real doses after the origin); a product counts with a borrowed share for the months of the window before
  its launch: the share of the latest earlier launch of the same disease and age group in its first three months,
  from data on or before the origin only.

Pure functions; every date is an explicit argument.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from schedpred import due_dates, groups

WINDOW_MONTHS = 3  # the share of a product is the mean of the monthly shares of the three months before the prediction month
BORROW_DAYS = 90  # a new product borrows the share of the earlier launch in its first three months


def _new_starts(dose_history: pd.DataFrame, regimen: pd.DataFrame, customer: pd.DataFrame,
                start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Dose 1 given at the provider in (start, end]: one row per dose and disease, with age group and product."""
    d = dose_history[dose_history.source.eq("internal") & dose_history.completed_on.notna()
                     & dose_history.vaccine_id.notna() & dose_history.dose_no.eq(1)]
    d = d[(d.completed_on.dt.normalize() > start) & (d.completed_on.dt.normalize() <= end)]
    d = d.merge(regimen.drop_duplicates("regimen_id")[["regimen_id", "disease_list"]].rename(
        columns={"disease_list": "regimen_diseases"}), on="regimen_id", how="left")
    d = d.assign(disease=d.regimen_diseases.map(due_dates.split_diseases)).explode("disease").dropna(subset=["disease"])
    birth = customer.drop_duplicates("customer_id").set_index("customer_id").birth_date
    d["age_bin"] = groups.age_bin(d.customer_id.map(birth), d.completed_on.dt.normalize()).to_numpy() if len(d) else []
    return d[["customer_id", "disease", "age_bin", "vaccine_id", "completed_on"]]


def _month_start(x) -> pd.Timestamp:
    return pd.Timestamp(x).normalize().replace(day=1)


def _borrowed_shares(dose_history: pd.DataFrame, regimen: pd.DataFrame, customer: pd.DataFrame,
                     origin: pd.Timestamp) -> pd.DataFrame:
    """Share a new product borrows: the share its predecessor had among the new starts of the same disease and age
    group in its own first three months (the latest earlier launch of the disease; products launched in the same month: the higher product id), from
    doses on or before the origin.
    Output: disease, age_bin, vaccine_id (the new product), launch_date, share."""
    first = regimen.drop_duplicates("regimen_id").dropna(subset=["product_id", "launch_date"])
    first = first.assign(disease=first.disease_list.map(due_dates.split_diseases)).explode("disease").dropna(subset=["disease"])
    first = first.groupby(["product_id", "disease"], as_index=False).launch_date.min()
    rows = []
    for p in first.itertuples(index=False):
        earlier = first[(first.disease == p.disease) & (first.launch_date < p.launch_date)].sort_values("launch_date")
        if earlier.empty:
            continue
        prev = earlier.iloc[-1]
        span_end = min(prev.launch_date + pd.Timedelta(days=BORROW_DAYS), pd.Timestamp(origin).normalize())
        if span_end <= prev.launch_date:
            continue
        early = _new_starts(dose_history, regimen, customer, prev.launch_date - pd.Timedelta(days=1), span_end)
        early = early[early.disease == p.disease]
        tot = early.groupby("age_bin", observed=True).size()
        got = early[early.vaccine_id == prev.product_id].groupby("age_bin", observed=True).size()
        for age_bin, n in tot.items():
            rows.append({"disease": p.disease, "age_bin": age_bin, "vaccine_id": int(p.product_id),
                         "launch_date": p.launch_date, "share": float(got.get(age_bin, 0)) / n})
    return pd.DataFrame(rows, columns=["disease", "age_bin", "vaccine_id", "launch_date", "share"])


def product_shares(dose_history: pd.DataFrame, regimen: pd.DataFrame, customer: pd.DataFrame,
                   prediction_month: pd.Timestamp, origin: pd.Timestamp,
                   predicted_doses: pd.DataFrame | None = None, window_months: int = WINDOW_MONTHS) -> pd.DataFrame:
    """Rolling three-month share of each product for the new starts of a disease and age group, for one prediction
    month.

    The share is the mean, over the ``window_months`` months before ``prediction_month``, of the monthly share:
    - a month that ends on or before the origin uses the real new starts of dose_history;
    - a month after the origin uses ``predicted_doses`` (what the forecast itself predicted for that month), never the
      real doses after the origin; a month without predicted rows raises ValueError;
    - for a month before the launch of a product, the product counts with its borrowed share (see _borrowed_shares)
      and the other products are scaled to fill the rest. A product launched after prediction_month is not offered.
    Input: dose_history, regimen (regimen_catalog output, with launch_date), customer; prediction_month (any day of the
    month); origin; predicted_doses with columns month (first day of the month), disease, age_bin, vaccine_id, n_doses.
    Output: disease, age_bin, vaccine_id, share (sums to 1 for a disease and age group), months_real, months_predicted,
    months_borrowed.
    Example: November 2025 (origin 2025-10-31) uses the real doses of August to October 2025; January 2026 uses October
    (real) and November and December (predicted); March 2026 uses December to February (all predicted).
    """
    pm, origin = _month_start(prediction_month), pd.Timestamp(origin).normalize()
    months = [pm - pd.DateOffset(months=k) for k in range(window_months, 0, -1)]
    borrowed = _borrowed_shares(dose_history, regimen, customer, origin)
    parts = []
    for m in months:
        month_end = m + pd.DateOffset(months=1) - pd.Timedelta(days=1)
        if month_end <= origin:
            c = _new_starts(dose_history, regimen, customer, m - pd.Timedelta(days=1), month_end)
            c = c.groupby(["disease", "age_bin", "vaccine_id"], observed=True).size().rename("n_doses").reset_index()
            basis = "real"
        else:
            if predicted_doses is None or not (pd.to_datetime(predicted_doses.month) == m).any():
                raise ValueError(f"no predicted doses for {m:%Y-%m}: real doses after the origin are never used")
            pdz = predicted_doses[pd.to_datetime(predicted_doses.month) == m]
            c = pdz[["disease", "age_bin", "vaccine_id", "n_doses"]]
            basis = "predicted"
        c = c.assign(share=c.n_doses / c.groupby(["disease", "age_bin"], observed=True).n_doses.transform("sum"))
        c["vaccine_id"] = c.vaccine_id.astype("Int64")
        c["basis"] = basis
        # products launched after this month borrow a share (only the ones offered by prediction_month)
        b = borrowed[(borrowed.launch_date > m) & (borrowed.launch_date <= pm + pd.DateOffset(months=1) - pd.Timedelta(days=1))]
        if len(b):
            b = b.merge(c[["disease", "age_bin"]].drop_duplicates(), on=["disease", "age_bin"])
            tot = b.groupby(["disease", "age_bin"], observed=True).share.sum().rename("_b")
            c = c.merge(tot, on=["disease", "age_bin"], how="left").fillna({"_b": 0.0})
            c["share"] = c.share * (1 - c._b)
            c = pd.concat([c.drop(columns="_b"), b.assign(vaccine_id=b.vaccine_id.astype("Int64"), basis="borrowed",
                                                          n_doses=0)[["disease", "age_bin", "vaccine_id", "share", "n_doses", "basis"]]],
                          ignore_index=True)
        parts.append(c.assign(month=m))
    allm = pd.concat(parts, ignore_index=True)
    key = ["disease", "age_bin"]
    n_months = allm.groupby(key, observed=True).month.nunique().rename("_n")
    out = allm.groupby(key + ["vaccine_id"], observed=True).agg(
        share=("share", "sum"), months_real=("basis", lambda x: int((x == "real").sum())),
        months_predicted=("basis", lambda x: int((x == "predicted").sum())),
        months_borrowed=("basis", lambda x: int((x == "borrowed").sum()))).reset_index().merge(n_months, on=key)
    out["share"] = out.share / out._n
    return out.drop(columns="_n").astype({"vaccine_id": "Int64"})[
        ["disease", "age_bin", "vaccine_id", "share", "months_real", "months_predicted", "months_borrowed"]].reset_index(drop=True)


def combine_diseases_into_doses(disease_probs: pd.DataFrame, candidates: pd.DataFrame, threshold: float,
                                shares: pd.DataFrame | None = None) -> pd.DataFrame:
    """Turn one probability per disease into doses (one 6-in-1 vial = one dose). Pure.

    Input:
    - disease_probs: customer_id, candidate_id, disease, prob (the model output, one row per candidate);
    - candidates: candidate_id, candidate_kind, reference_dose_id, regimen_id, product_id (and optionally age_bin),
      one row per candidate of the same customers (the state candidates or the spell candidates);
    - threshold: a dose is predicted when its probability is at least this value;
    - shares: optional output of product_shares for the prediction month; without it a new start keeps the product of
      its reference dose.
    Output: customer_id, dose_id, candidate_kind, regimen_id, product_id, diseases (a tuple), prob, is_predicted.
    Series in progress: the diseases of one reference dose make one dose, prob = mean of their probabilities.
    New start (new_disease, comeback): each disease with prob >= threshold goes to the product with the largest
    share for its disease and age group; diseases that go to the same product are one dose, prob = their mean.
    Diseases below the threshold stay as their own unpredicted rows, so a ranking over doses exists.
    Example: a series dose with disease probabilities 0.9, 0.9, 0.85, 0.6, 0.5, 0.4 and threshold 0.5 -> one dose,
    prob 0.69, predicted; summed over diseases it would have counted six times.
    """
    c_cols = [x for x in ("candidate_id", "candidate_kind", "reference_dose_id", "regimen_id", "product_id", "age_bin")
              if x in candidates]
    m = disease_probs[["customer_id", "candidate_id", "disease", "prob"]].merge(
        candidates[c_cols].drop_duplicates("candidate_id"), on="candidate_id", how="left")
    series = m[m.candidate_kind.eq("series_in_progress")]
    parts = []
    if len(series):
        g = series.groupby(["customer_id", "reference_dose_id"], sort=False)
        s = g.agg(candidate_kind=("candidate_kind", "first"), regimen_id=("regimen_id", "first"),
                  product_id=("product_id", "first"), diseases=("disease", lambda x: tuple(sorted(x))),
                  prob=("prob", "mean")).reset_index().rename(columns={"reference_dose_id": "dose_id"})
        parts.append(s)
    new = m[~m.candidate_kind.eq("series_in_progress")].copy()
    if len(new):
        new["product"] = new.product_id
        if shares is not None and len(shares):
            if "age_bin" in new:
                top = shares.sort_values("share", ascending=False).drop_duplicates(["disease", "age_bin"])
                new = new.merge(top[["disease", "age_bin", "vaccine_id"]], on=["disease", "age_bin"], how="left")
            else:
                top = shares.groupby(["disease", "vaccine_id"], as_index=False).share.sum().sort_values(
                    "share", ascending=False).drop_duplicates("disease")
                new = new.merge(top[["disease", "vaccine_id"]], on="disease", how="left")
            new["product"] = new.vaccine_id.where(new.vaccine_id.notna(), new.product_id)
        new["is_hit"] = new.prob >= threshold
        hit = new[new.is_hit & new["product"].notna()]
        if len(hit):
            g = hit.groupby(["customer_id", "product"], sort=False)
            h = g.agg(candidate_kind=("candidate_kind", "first"), regimen_id=("regimen_id", "first"),
                      diseases=("disease", lambda x: tuple(sorted(x))), prob=("prob", "mean")).reset_index()
            h["product_id"] = h["product"]
            h["dose_id"] = h.customer_id + "#" + h["product"].astype(int).astype(str) + "#new"
            parts.append(h.drop(columns="product"))
        rest = new[~new.index.isin(hit.index)]
        if len(rest):
            r = rest.assign(diseases=rest.disease.map(lambda x: (x,)), dose_id=rest.candidate_id)
            parts.append(r[["customer_id", "dose_id", "candidate_kind", "regimen_id", "product_id", "diseases", "prob"]])
    if not parts:
        return pd.DataFrame(columns=["customer_id", "dose_id", "candidate_kind", "regimen_id", "product_id",
                                     "diseases", "prob", "is_predicted"])
    out = pd.concat(parts, ignore_index=True)
    out["is_predicted"] = out.prob >= threshold
    return out[["customer_id", "dose_id", "candidate_kind", "regimen_id", "product_id", "diseases", "prob",
                "is_predicted"]].reset_index(drop=True)
