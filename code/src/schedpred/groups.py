"""Group labels shared by the generator, loaders and models: age bin, cohort, customer type,
strata id. Rules from data_spec conventions and project rules 8f/8g/8g2. All functions are vectorised
and take the reference date explicitly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from schedpred import config


def age_in_months(birth_date: pd.Series, at: pd.Series | pd.Timestamp) -> pd.Series:
    """Completed months of age at ``at`` (a birthday on the 31st counts as reached at month end)."""
    b = pd.to_datetime(pd.Series(birth_date))
    if isinstance(at, pd.Timestamp):
        a = pd.Series(at, index=b.index)
    else:
        a = pd.to_datetime(pd.Series(at)).set_axis(b.index)
    months = (a.dt.year - b.dt.year) * 12 + (a.dt.month - b.dt.month)
    # Not yet reached the day of month (clipped to the last day of the target month).
    birth_day = np.minimum(b.dt.day, a.dt.days_in_month)
    return (months - (a.dt.day < birth_day)).astype("Int64")


def age_bin(birth_date: pd.Series, at: pd.Series | pd.Timestamp) -> pd.Series:
    """One of the 16 ``config.AGE_BIN_LABELS``; <NA> if age is unknown or negative."""
    months = age_in_months(birth_date, at)
    edges = list(config.AGE_BIN_EDGES_MONTHS) + [np.inf]
    bins = pd.cut(months.astype("float"), bins=edges, right=False, labels=config.AGE_BIN_LABELS)
    return bins.astype("string")


def cohort(first_visit_date: pd.Series, active_in_window: pd.Series) -> pd.Series:
    """Strata cohort (project rules 8f), 5 labels.

    ``first_visit_date``: first dose at the provider (callers fill it with the first schedule
    row date when it is empty). ``active_in_window``: True if the customer had any activity at
    the provider in ``config.ACTIVE_WINDOW`` (2023-11-01 -> 2025-10-31).
    """
    d = pd.to_datetime(pd.Series(first_visit_date))
    active = pd.Series(active_in_window, index=d.index).fillna(False).astype(bool)
    out = pd.Series(pd.NA, index=d.index, dtype="string")
    before = d.lt(config.ACTIVE_WINDOW[0]).fillna(False)
    out[before & active] = "before_2023"
    out[before & ~active] = "returning"
    for label, start, end in config.YEAR_COHORTS:
        out[d.between(start, end).fillna(False)] = label
    return out


def provider_activity(dose_history: pd.DataFrame) -> pd.DataFrame:
    """Dated activity at the provider (project rules 8a/8k): internal doses given and internal schedule
    rows created. Returns columns customer_id, date, center_id, where center_id is the injection
    center (the regimen center if empty, project rules 8l). External doses never count."""
    internal = dose_history[dose_history.source == "internal"]
    if "injection_center_id" in internal:
        internal = internal.assign(center_id=internal.injection_center_id.fillna(internal.center_id))
    given = internal.loc[internal.completed_on.notna(), ["customer_id", "completed_on", "center_id"]]
    given = given.rename(columns={"completed_on": "date"})
    created = internal[["customer_id", "schedule_created_at", "center_id"]].copy()
    created["date"] = created.pop("schedule_created_at").dt.normalize()
    return pd.concat([given, created], ignore_index=True)


def customer_group(
    first_visit_date: pd.Series, activity: pd.DataFrame, origin: pd.Timestamp = config.FORECAST_ORIGIN
) -> pd.Series:
    """Customer group at an origin (project rules 8m), indexed like ``first_visit_date`` (by customer_id).

    - ``tracked``: activity at the provider in the 2 years up to the end of ``origin``.
    - ``new``: first visit after ``origin``.
    - ``returning``: first visit before that 2-year window, no activity in it, activity after ``origin``.
    - ``inactive``: none of the above (left before the window and has not come back).

    Pass ``first_visit_date`` already filled with the first schedule row date where it is empty
    (project rules 8g2). ``new`` and ``returning`` look at activity AFTER the origin. Use them only to build bottom-up
    component 3 from a past origin or to evaluate, never as a feature at the origin.
    """
    fv = pd.to_datetime(pd.Series(first_visit_date))
    window_start = origin.normalize() - pd.DateOffset(years=2) + pd.Timedelta(days=1)
    end_of_origin = origin.normalize()
    act = activity[activity.customer_id.isin(fv.index)]
    in_window = act[act.date.between(window_start, end_of_origin)].customer_id.unique()
    after = act[act.date > end_of_origin].customer_id.unique()
    out = pd.Series("inactive", index=fv.index, dtype="string")
    out[fv.index.isin(after) & fv.lt(window_start).fillna(False).to_numpy()] = "returning"
    out[(fv > end_of_origin).fillna(False)] = "new"
    out[fv.index.isin(in_window)] = "tracked"
    return out


def customer_type_at(
    first_package_date: pd.Series, first_single_date: pd.Series, at: pd.Series | pd.Timestamp
) -> pd.Series:
    """package / single / hybrid / none from purchases on or before ``at`` (project rules 8g2)."""
    p = pd.to_datetime(pd.Series(first_package_date)).le(at).fillna(False).to_numpy()
    s = pd.to_datetime(pd.Series(first_single_date)).le(at).fillna(False).to_numpy()
    labels = np.select([p & s, p, s], ["hybrid", "package", "single"], default="none")
    return pd.Series(labels, index=pd.Series(first_package_date).index, dtype="string")


def strata_id(cohort: pd.Series, age_bin: pd.Series, region: pd.Series, customer_type: pd.Series) -> pd.Series:
    sep = config.STRATA_SEP
    return (
        cohort.astype("string") + sep + age_bin.astype("string") + sep
        + region.astype("string") + sep + customer_type.astype("string")
    )


def split_strata_id(strata: pd.Series) -> pd.DataFrame:
    """Inverse of :func:`strata_id`; tolerant of spaces around the separator."""
    parts = strata.astype("string").str.split(config.STRATA_SEP, expand=True, regex=False)
    parts.columns = ["cohort", "age_bin", "internal_region", "customer_type"]
    return parts.apply(lambda col: col.str.strip())


def week_start(d: pd.Series) -> pd.Series:
    """Monday of the ISO week containing each date."""
    d = pd.to_datetime(pd.Series(d)).dt.normalize()
    return d - pd.to_timedelta(d.dt.day_of_week, unit="D")
