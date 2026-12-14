"""Inputs of the discrete-time hazard model (data contract, clause 4.1; module hazard).

File name and names: this file was called preprocess_hazard.py until 2026-12-09. The names that other modules
call are hazard_calendar_features_of_dates (old calendar_features), hazard_is_validation_customer (old
validation_customers), HAZARD_VALIDATION_CUSTOMER_SHARE and HAZARD_VALIDATION_CUSTOMER_SEED. Renamed columns (for example days_after_due_date, old days_vs_due; days_after_tet, old
days_to_tet: negative before Tet).

This file turns the shared model inputs of part 3 of the data contract (visits, spells, candidates)
into the two training tables of the hazard model:

* person-day rows: one row per day of a waiting spell, with the label "a visit happens on this day"
  (the date part of the model);
* visit-candidate rows: one row per candidate dose at each real visit, with the label "this dose was
  given at the visit" (the dose part of the model).

Main rules
* Every function takes the cut-off dates as arguments. Nothing after the forecast origin is used for
  training, and the features of a spell use only what is known at the last provider visit.
* Every day with a visit (label 1) is kept. The no-visit days (label 0) of a waiting spell are grouped in blocks of calendar
  weeks (Monday to Sunday; 7 or 14 days) and one random no-visit day is kept per spell and block, with a no_visit_days_weight equal to the
  number of no-visit days of the spell in the block; the training weight is that number times the customer sample_weight.
  The weighted fit then estimates the same coefficients as the full table. Subsampling is for training
  rows only.
* Scaling and one-hot encoding are fitted on training rows only (``HazardPreprocessor``) and saved
  with the run.
* The calendar of public holidays is the module constant ``HOLIDAY_RANGES`` below, with the evidence
  of every entry.

Day convention: day j of a spell is the date ``start_date + j days``. Day 731 means "later than two
years" and is a separate term of the model (see ``build_person_days``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from schedpred import config
from schedpred.evaluation import HAZARD_DAYS

# ---------------------------------------------------------------------------------------------
# Holiday calendar
# ---------------------------------------------------------------------------------------------
# Each entry is (first day, last day, kind, evidence). Kind "tet" sets is_tet_holiday, kind "public"
# sets is_public_holiday. A range is the whole continuous break announced for public employees,
# including the weekend days inside it.
# Evidence: A = a news site or provincial portal quotes an official document number or the issuing
# body; B = a news article only; C = calculated from the Labour Code and the lunar date,
# not seen in any official text. Every range below is UNVERIFIED against the original official text
# (it could not be opened).
# Two deliberate choices: 2026-01-01 is one day only, and 2027-11-24 is left out of this
# list, although the official file data/raw/fct_lich_nghi_le_weekly.xlsx lists that day as a holiday
# (see ``compare_with_calendar_week``).
HOLIDAY_RANGES: tuple[tuple[str, str, str, str], ...] = (
    ("2023-12-30", "2024-01-01", "public", "B: New Year 2024, a news article"),
    ("2024-02-08", "2024-02-14", "tet", "B: notice of the labour ministry of 2024-01-15, via a provincial portal"),
    ("2024-04-18", "2024-04-18", "public", "B: Hung Kings, a news article"),
    ("2024-04-27", "2024-05-01", "public", "A: government office document 2450/VPCP-KGVX of 2024-04-12"),
    ("2024-08-31", "2024-09-03", "public", "B: National Day 2024, a news article"),
    ("2025-01-01", "2025-01-01", "public", "B: New Year 2025, news articles"),
    ("2025-01-25", "2025-02-02", "tet", "A: government office document 8726/VPCP-KGVX of 2024-11-26"),
    ("2025-04-05", "2025-04-07", "public", "B: Hung Kings 2025, news articles"),
    ("2025-04-30", "2025-05-04", "public", "A: government office document 8726/VPCP-KGVX of 2024-11-26"),
    ("2025-08-30", "2025-09-02", "public", "A: government office document 8726/VPCP-KGVX of 2024-11-26"),
    ("2026-01-01", "2026-01-01", "public", "C: Labour Code, one day"),
    ("2026-02-14", "2026-02-22", "tet", "A: interior ministry notice, government office documents 9859/VPCP-KGVX and 8764/BNV-CVL"),
    ("2026-04-25", "2026-04-27", "public", "B: Hung Kings 2026 (Sunday, day off moved to Monday), a news article"),
    ("2026-04-30", "2026-05-03", "public", "B: 30 April and 1 May 2026, a news article"),
    ("2026-08-29", "2026-09-02", "public", "A: interior ministry notice (reported as 9441/TB-BNV)"),
    ("2026-11-24", "2026-11-24", "public", "A: government office document 10065/VPCP-KGVX of 2026-10-02"),
    ("2027-01-01", "2027-01-03", "public", "C: calculated, an article marked it as expected"),
    ("2027-02-04", "2027-02-10", "tet", "A: government office document 10065/VPCP-KGVX of 2026-10-02"),
    ("2027-04-16", "2027-04-18", "public", "C: calculated, an article marked it as expected"),
    ("2027-04-30", "2027-05-03", "public", "C: calculated, an article marked it as expected"),
    ("2027-09-02", "2027-09-05", "public", "A: government office document 10065/VPCP-KGVX of 2026-10-02"),
)

# First day of the Lunar New Year 2028 (26 January 2028); config.TET_DATES stops at 2027. Used only so that days_after_tet stays meaningful for predicted days in 2027 and 2028.
EXTRA_TET_DATES: tuple[pd.Timestamp, ...] = (pd.Timestamp("2028-01-26"),)

DAYS_TO_TET_LIMIT = 180  # days_after_tet is clipped to [-180, 180]
SPLINE_KNOTS = (7, 14, 28, 56, 90, 180, 365, 545)
LATER_DAY = HAZARD_DAYS  # 731: "later than two years"
# One switch for the rule about day 731, so that both rules can be compared. The shared inputs
# give a spell that lasts more than 730 days duration 731 and event 0. With the switch False the person-day
# table has rows for days 1..730 only (label 0), and the hazard of day 731 is fixed to 1 at prediction time,
# so the whole probability of "later than two years" equals the survival at day 730. With the switch True the
# table also has a row for day 731 with label = event (always 0 with these inputs, so the model would learn a
# hazard of about 0 on day 731 and the "later" mass would be lost). Change this one constant to switch.
DAY_731_ROW = False
MAX_OBSERVED_DAY = LATER_DAY - 1  # 730
DAYS_PER_MONTH = 30.4375
HAZARD_VALIDATION_CUSTOMER_SHARE = 0.15  # share of training customers held out for the dose thresholds
HAZARD_VALIDATION_CUSTOMER_SEED = 0  # seed of the held-out customer hash, shared with the other models so that every model holds out the same customers

# Fixed fill value of days_after_due_date when no candidate has a due date (a flag column tells which rows).
DAYS_AFTER_DUE_DATE_FILL = 0.0
DAYS_AFTER_DUE_DATE_LIMIT = 60  # days_after_due_date is cut to [-60, 60]
SERIES_IN_PROGRESS = "series_in_progress"  # candidates.candidate_kind of the next dose of a series in progress
# the nine bins of days_after_due_date: (column name, lowest value, highest value)
DUE_BINS = (
    ("due_bin_29_plus_days_before", -10**9, -29), ("due_bin_15_to_28_days_before", -28, -15), ("due_bin_8_to_14_days_before", -14, -8),
    ("due_bin_1_to_7_days_before", -7, -1), ("due_bin_on_due_date", 0, 0), ("due_bin_1_to_7_days_after", 1, 7),
    ("due_bin_8_to_14_days_after", 8, 14), ("due_bin_15_to_28_days_after", 15, 28), ("due_bin_29_plus_days_after", 29, 10**9),
)
DUE_BIN_COLUMNS = [name for name, _low, _high in DUE_BINS]


# ---------------------------------------------------------------------------------------------
# Calendar features
# ---------------------------------------------------------------------------------------------
def _holiday_day_sets(kind: str) -> np.ndarray:
    """All days (as numpy datetime64[D]) of the ranges of one kind in HOLIDAY_RANGES."""
    days = []
    for first, last, entry_kind, _evidence in HOLIDAY_RANGES:
        if entry_kind == kind:
            days.extend(pd.date_range(first, last, freq="D").values.astype("datetime64[D]"))
    return np.array(sorted(set(days)), dtype="datetime64[D]")


def _tet_array() -> np.ndarray:
    dates = list(config.TET_DATES.values()) + list(EXTRA_TET_DATES)
    return np.array(sorted(pd.Timestamp(d) for d in dates), dtype="datetime64[D]")


def hazard_calendar_features_of_dates(days: pd.Series | pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar tags of each date (appendix "Seasonal Features" of the report).

    Input: a column of dates. Output: a DataFrame with the same order and columns day_of_week (0 =
    Monday), month, days_after_tet (signed days to the nearest first day of the Lunar New Year, negative
    before it, clipped to +-180), is_tet_holiday and is_public_holiday (0 or 1).
    Example: 2025-01-27 gives days_after_tet = -2, because the first day of Tet 2025 is 2025-01-29.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(np.asarray(days))).normalize()
    d64 = dates.values.astype("datetime64[D]")
    tets = _tet_array()
    pos = np.searchsorted(tets, d64)
    prev_t = tets[np.clip(pos - 1, 0, len(tets) - 1)]
    next_t = tets[np.clip(pos, 0, len(tets) - 1)]
    to_prev = (d64 - prev_t).astype(np.int64)  # >= 0 when prev_t is on or before the day
    to_next = (d64 - next_t).astype(np.int64)  # <= 0 when next_t is on or after the day
    use_prev = np.abs(to_prev) <= np.abs(to_next)
    signed = np.where(use_prev, to_prev, to_next)
    signed = np.clip(signed, -DAYS_TO_TET_LIMIT, DAYS_TO_TET_LIMIT)
    return pd.DataFrame({
        "day_of_week": dates.day_of_week.values.astype(np.int8),
        "month": dates.month.values.astype(np.int8),
        "days_after_tet": signed.astype(np.float32),
        "is_tet_holiday": np.isin(d64, _holiday_day_sets("tet")).astype(np.int8),
        "is_public_holiday": np.isin(d64, _holiday_day_sets("public")).astype(np.int8),
    })


def compare_with_calendar_week(calendar_week: pd.DataFrame, first_day="2023-11-01", last_day="2027-12-31") -> pd.DataFrame:
    """Compare the holiday list with the official weekly counts (clause 2.1, table calendar_week).

    Input: the table calendar_week (columns week_start, tet_days_in_week, holiday_days_in_week).
    Output: one row for every week where the number of listed days differs from the official count:
    week_start, listed_tet_days, official_tet_days, listed_public_days, official_public_days. The list
    is never changed by this function; the weeks it returns are for checking by hand.
    Example: the week of 2024-02-05 lists 5 Tet days (8 to 11 February, 12 to 14 are in the next week),
    the official file counts 2.
    """
    weeks = calendar_week.copy()
    weeks["week_start"] = pd.to_datetime(weeks["week_start"])
    weeks = weeks[(weeks["week_start"] >= pd.Timestamp(first_day)) & (weeks["week_start"] <= pd.Timestamp(last_day))]
    tet_days = pd.DatetimeIndex(_holiday_day_sets("tet"))
    public_days = pd.DatetimeIndex(_holiday_day_sets("public"))

    def count_in_week(days: pd.DatetimeIndex, start: pd.Timestamp) -> int:
        return int(((days >= start) & (days < start + pd.Timedelta(days=7))).sum())

    rows = []
    for _, week in weeks.iterrows():
        start = week["week_start"]
        listed_tet = count_in_week(tet_days, start)
        listed_public = count_in_week(public_days, start)
        official_tet = int(week["tet_days_in_week"])
        official_public = int(week["holiday_days_in_week"])
        if listed_tet != official_tet or listed_public != official_public:
            rows.append({
                "week_start": start, "listed_tet_days": listed_tet, "official_tet_days": official_tet,
                "listed_public_days": listed_public, "official_public_days": official_public,
            })
    return pd.DataFrame(rows, columns=[
        "week_start", "listed_tet_days", "official_tet_days", "listed_public_days", "official_public_days"])


# ---------------------------------------------------------------------------------------------
# Day spline
# ---------------------------------------------------------------------------------------------
def day_spline_basis(day: np.ndarray, knots: tuple[int, ...] = SPLINE_KNOTS) -> pd.DataFrame:
    """Linear spline columns over the day of a spell, plus the separate term for day 731.

    Input: array of days (1 to 731). Output: DataFrame with columns day_linear (day / 100),
    day_hinge_<knot> = max(0, day - knot) / 100 for each knot, and day_is_later (1 on day 731). Day 731
    ("later than two years") is not on the spline: its spline columns use day 730 and day_is_later is 1.
    Example: day 10 with knots (7, 14) gives day_linear 0.10, day_hinge_7 0.03, day_hinge_14 0.0.
    """
    day = np.asarray(day, dtype=np.int64)
    later = (day >= LATER_DAY).astype(np.int8)
    clipped = np.minimum(day, MAX_OBSERVED_DAY).astype(np.float32)
    columns = {"day_linear": clipped / 100.0}
    for knot in knots:
        columns[f"day_hinge_{knot}"] = np.maximum(0.0, clipped - knot) / 100.0
    columns["day_is_later"] = later
    return pd.DataFrame(columns)


# ---------------------------------------------------------------------------------------------
# History features at the start of a spell
# ---------------------------------------------------------------------------------------------
HISTORY_COLUMNS = ["visit_count_before", "external_visit_share", "has_multi_dose_visit", "last_visit_gap_days",
                   "mean_visit_gap_days", "last_visit_dose_count"]


def history_features(visits: pd.DataFrame) -> pd.DataFrame:
    """Habit features of each customer as of each visit date, from the visits table (clause 3.2).

    Input: visits with columns customer_id, visit_date, source, n_doses (days_since_previous_visit is ignored; gaps are recomputed from the dates) (one row per
    customer and visit date, any order). Output: one row per visit with customer_id, visit_date and
    the columns in HISTORY_COLUMNS, each computed from the visits on or before that date:
    visit_count_before (number of visits so far, this one is_given_at_next_visit), external_visit_share, has_multi_dose_visit
    (1 if a visit had three or more doses), last_visit_gap_days (gap before this visit, 0 for the first),
    mean_visit_gap_days (mean gap so far, 0 for the first visit), last_visit_dose_count.
    The same function is used for training spells (the row of the spell's start date) and for a
    CustomerState (the row of its last provider visit), so training and prediction agree.
    Example: visits on days 0 (provider), 30 (external) and 60 (provider, 3 doses): at day 60 the
    history is visit_count_before 3, external_visit_share 1/3, has_multi_dose_visit 1, last_visit_gap_days 30,
    mean_visit_gap_days 30, last_visit_dose_count 3.
    """
    v = visits[["customer_id", "visit_date", "source", "n_doses"]].copy()
    v["visit_date"] = pd.to_datetime(v["visit_date"])
    v = v.sort_values(["customer_id", "visit_date"], kind="stable").reset_index(drop=True)
    grouped = v.groupby("customer_id", sort=False)
    v["_external"] = (v["source"] == "external").astype(np.float64)
    v["_multi"] = (v["n_doses"] >= 3).astype(np.float64)
    # the gaps are recomputed from the dates of the visits given here, never read from the stored column days_since_previous_visit: that column is
    # counted on all visits, including some not known at the origin, so it could point to a visit that is not in this table
    gap = grouped["visit_date"].diff().dt.days.fillna(0).astype(np.float64)
    v["_gap"] = gap
    out = pd.DataFrame({"customer_id": v["customer_id"], "visit_date": v["visit_date"]})
    out["visit_count_before"] = (grouped.cumcount() + 1).astype(np.float32)
    out["external_visit_share"] = (grouped["_external"].cumsum() / out["visit_count_before"]).astype(np.float32)
    out["has_multi_dose_visit"] = grouped["_multi"].cummax().astype(np.float32)
    out["last_visit_gap_days"] = gap.astype(np.float32)
    # mean gap over the earlier gaps: the first visit has no gap, so the divisor is the number of visits - 1
    visits_with_gap = (out["visit_count_before"] - 1).clip(lower=1)
    out["mean_visit_gap_days"] = np.where(out["visit_count_before"] > 1, grouped["_gap"].cumsum() / visits_with_gap, 0.0).astype(np.float32)
    out["last_visit_dose_count"] = v["n_doses"].astype(np.float32)
    return out


def history_at_starts(visits: pd.DataFrame, starts: pd.DataFrame) -> pd.DataFrame:
    """History features at the start date of each spell (or at the last provider visit of a customer state).

    Input: visits (columns customer_id, visit_date, source, n_doses, days_since_previous_visit, and optionally entered_in_system_date, the date the record
    entered the system) and starts (columns key, customer_id, start_date; one row per spell). Output: one row per key with the
    HISTORY_COLUMNS and has_no_history (1 when the start date has no visit row).
    Without the column entered_in_system_date the features are those of ``history_features`` at the start date (every visit dated on or
    before it). With entered_in_system_date, only visits with visit_date and entered_in_system_date both on or before the start date count, and
    the gaps are recomputed on those visits (a visit entered after the start date is invisible at the start, so it cannot be
    used without leaking later information). The same function serves training and prediction.
    Example: an external dose dated 2024-02-01 and entered on 2024-05-10 is not used by the spell that starts on 2024-03-01.
    """
    s = starts[["key", "customer_id", "start_date"]].copy()
    s["start_date"] = pd.to_datetime(s["start_date"])
    if "entered_in_system_date" not in visits.columns:
        hist = history_features(visits)
        out = s.merge(hist, left_on=["customer_id", "start_date"], right_on=["customer_id", "visit_date"], how="left")
        out["has_no_history"] = out["visit_count_before"].isna().astype(np.int8)
        for column in HISTORY_COLUMNS:
            out[column] = out[column].fillna(0).astype(np.float32)
        return out[["key", *HISTORY_COLUMNS, "has_no_history"]].reset_index(drop=True)
    v = visits[["customer_id", "visit_date", "entered_in_system_date", "source", "n_doses"]].copy()
    v["visit_date"] = pd.to_datetime(v["visit_date"])
    v["entered_in_system_date"] = pd.to_datetime(v["entered_in_system_date"])
    parts = []
    for first in range(0, len(s), 50_000):
        chunk = s.iloc[first:first + 50_000]
        m = chunk.merge(v, on="customer_id", how="inner")
        m = m[(m["visit_date"] <= m["start_date"]) & (m["entered_in_system_date"] <= m["start_date"])]
        m = m.sort_values(["key", "visit_date"], kind="stable")
        m["gap"] = m.groupby("key", sort=False)["visit_date"].diff().dt.days
        m["external"] = (m["source"] == "external").astype(np.float64)
        m["multi"] = (m["n_doses"] >= 3).astype(np.float64)
        g = m.groupby("key", sort=False)
        res = pd.DataFrame({
            "visit_count_before": g.size().astype(np.float32),
            "external_visit_share": g["external"].mean().astype(np.float32),
            "has_multi_dose_visit": g["multi"].max().astype(np.float32),
            "last_visit_gap_days": g["gap"].last().fillna(0).astype(np.float32),
            "mean_visit_gap_days": g["gap"].mean().fillna(0).astype(np.float32),
            "last_visit_dose_count": g["n_doses"].last().astype(np.float32),
            "last_date": g["visit_date"].last(),
        })
        parts.append(res)
    res = pd.concat(parts) if parts else pd.DataFrame(columns=["visit_count_before", "external_visit_share", "has_multi_dose_visit",
                                                                 "last_visit_gap_days", "mean_visit_gap_days", "last_visit_dose_count", "last_date"])
    out = s.merge(res, left_on="key", right_index=True, how="left")
    # the visit that starts the spell must be among the visible ones; otherwise the history is missing
    out["has_no_history"] = (out["last_date"] != out["start_date"]).astype(np.int8)
    for column in HISTORY_COLUMNS:
        out[column] = out[column].fillna(0).astype(np.float32)
    return out[["key", *HISTORY_COLUMNS, "has_no_history"]].reset_index(drop=True)


def spell_features(spells: pd.DataFrame, visits: pd.DataFrame, customer: pd.DataFrame, dose_feat: pd.DataFrame | None = None) -> pd.DataFrame:
    """Static features of each waiting spell, known at the spell's start date.

    Input: spells (clause 3.3, one provider visit to the next), visits (clause 3.2), customer
    (birth_date, sex, first_visit_date). Output: DataFrame with one row per spell row in the order of
    ``spells`` and columns spell_id, customer_id, start_date, sex, age_at_spell_start_months, age_at_first_visit_months and the
    HISTORY_COLUMNS. Spells whose start date has no row in visits get zeros and the column
    has_no_history = 1 (they should not exist; the flag makes them visible).
    dose_feat (optional): table with spell_id and the columns past_switch_count, mean_past_delay_days and is_past_delay_missing
    (from ``dose_history_features`` on the doses known at each spell's start date); without it these three columns are
    0, 0 and 1 (missing). Example: a girl born on 2024-01-01 with a spell starting 2025-01-01 has age_at_spell_start_months 12.0.
    """
    s = spells[["spell_id", "customer_id", "start_date"]].copy()
    s["start_date"] = pd.to_datetime(s["start_date"])
    hist = history_at_starts(visits, s.rename(columns={"spell_id": "key"}))
    merged = s.merge(hist.rename(columns={"key": "spell_id"}), on="spell_id", how="left")
    cust = customer[["customer_id", "birth_date", "sex", "first_visit_date"]].copy()
    cust["birth_date"] = pd.to_datetime(cust["birth_date"])
    cust["first_visit_date"] = pd.to_datetime(cust["first_visit_date"])
    merged = merged.merge(cust, on="customer_id", how="left")
    merged["age_at_spell_start_months"] = ((merged["start_date"] - merged["birth_date"]).dt.days / DAYS_PER_MONTH).astype(np.float32)
    merged["age_at_first_visit_months"] = ((merged["first_visit_date"] - merged["birth_date"]).dt.days / DAYS_PER_MONTH).astype(np.float32)
    merged["sex"] = merged["sex"].fillna("unknown")
    if dose_feat is not None:
        merged = merged.merge(dose_feat[["spell_id", "past_switch_count", "mean_past_delay_days", "is_past_delay_missing"]], on="spell_id", how="left")
        merged["past_switch_count"] = merged["past_switch_count"].fillna(0).astype(np.float32)
        merged["is_past_delay_missing"] = merged["is_past_delay_missing"].fillna(1).astype(np.float32)
        merged["mean_past_delay_days"] = merged["mean_past_delay_days"].fillna(0).astype(np.float32)
    else:
        merged["past_switch_count"] = np.float32(0)
        merged["mean_past_delay_days"] = np.float32(0)
        merged["is_past_delay_missing"] = np.float32(1)
    columns = ["spell_id", "customer_id", "start_date", "sex", "age_at_spell_start_months", "age_at_first_visit_months",
               "has_no_history", *HISTORY_COLUMNS, "past_switch_count", "mean_past_delay_days", "is_past_delay_missing"]
    return merged[columns].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Dose-history features (switches and delays of past doses)
# ---------------------------------------------------------------------------------------------
DOSE_HISTORY_COLUMNS = ["past_switch_count", "mean_past_delay_days", "is_past_delay_missing"]


def dose_history_features(doses: pd.DataFrame, step_date, key: str = "customer_id", all_keys=None) -> pd.DataFrame:
    """Number of past product switches and average past delay, from the doses known at ``step_date``.

    The same function serves training (doses of every training spell at its start date, from the shared ``doses_at``)
    and prediction (``CustomerState.doses``), so the two agree. Input:
    * doses: columns key (default customer_id), patient_regimen_id, dose_no, vaccine_id, completed_on, due_date
      (the other columns of CustomerState.doses are ignored);
    * step_date: a date, or a Series from key to date; only doses with completed_on on or before it count (explicit cut-off), and a due date
      counts only if the previous dose of the same course (the dose it was computed from) is also known at the cut-off;
    * all_keys: optional list of keys that must appear in the output (keys without doses get the empty values).
    Output: one row per key with past_switch_count (doses whose product differs from the previous dose of the same
    regimen course, in order of dose number), mean_past_delay_days (mean of completed_on minus due_date, in days, over the doses
    that have a due date; 0.0 when there is none), is_past_delay_missing (1 when no dose has a due date, so the 0.0 is
    only a fill so that scikit-learn can run) and n_delay_excluded (doses without a due date, which are left out of the mean).
    Example: dose 1 with product 10 on day 0, dose 2 with product 11 given on day 40 where the rule said day 30: one switch,
    average delay 10 days (dose 1 has no due date and is excluded: n_delay_excluded = 1).
    """
    d = doses[[key, "patient_regimen_id", "dose_no", "vaccine_id", "completed_on", "due_date"]].copy()
    d["completed_on"] = pd.to_datetime(d["completed_on"])
    d["due_date"] = pd.to_datetime(d["due_date"])
    if isinstance(step_date, pd.Series):
        cutoff = d[key].map(step_date)
    else:
        cutoff = pd.Series(pd.Timestamp(step_date), index=d.index)
    d = d.sort_values([key, "patient_regimen_id", "dose_no", "completed_on"], kind="stable")
    d["_in_cut"] = d["completed_on"].notna() & (d["completed_on"] <= pd.to_datetime(cutoff.loc[d.index]))
    # a due date is the completion date of the previous dose of the course plus its interval: it is valid at the cut-off only if that
    # previous dose is also known at the cut-off (a dose entered later, for example one given elsewhere, must not leak in)
    previous_known = d.groupby([key, "patient_regimen_id"], sort=False)["_in_cut"].shift(1)
    d.loc[d["_in_cut"] & (previous_known == False), "due_date"] = pd.NaT  # noqa: E712
    d = d[d["_in_cut"]]
    previous = d.groupby([key, "patient_regimen_id"], sort=False)["vaccine_id"].shift(1)
    d["switch"] = (previous.notna() & (previous != d["vaccine_id"])).astype(np.float64)
    d["delay"] = (d["completed_on"] - d["due_date"]).dt.days.astype("float64")  # NaN when due_date is empty
    g = d.groupby(key, sort=False)
    out = pd.DataFrame({
        "past_switch_count": g["switch"].sum(),
        "mean_past_delay_days": g["delay"].mean(),
        "n_delay_excluded": g["delay"].apply(lambda s: int(s.isna().sum())),
    })
    if all_keys is not None:
        out = out.reindex(pd.Index(all_keys, name=key))
    out["past_switch_count"] = out["past_switch_count"].fillna(0.0).astype(np.float32)
    out["is_past_delay_missing"] = out["mean_past_delay_days"].isna().astype(np.int8)
    out["mean_past_delay_days"] = out["mean_past_delay_days"].fillna(0.0).astype(np.float32)
    out["n_delay_excluded"] = out["n_delay_excluded"].fillna(0).astype(np.int64)
    return out.reset_index()[[key, *DOSE_HISTORY_COLUMNS, "n_delay_excluded"]]


# ---------------------------------------------------------------------------------------------
# Due-date features (they depend on the day)
# ---------------------------------------------------------------------------------------------
_KEY_OFFSET = 100_000  # shifts a due offset (days from spell start) to a positive number
_KEY_BASE = 1_000_000  # spell index times this base separates the spells in one sorted key array


def due_bins(days_after_due_date: np.ndarray, is_missing: np.ndarray | None = None) -> pd.DataFrame:
    """Nine yes/no columns that say in which bin around the due date a day lies (limits at 0, 7, 14 and 28 days before and after).

    Input: days_after_due_date (negative = before the due date) and optionally a boolean array that is True where there is no due date.
    Output: DataFrame of 0/1 integers with the columns ``DUE_BIN_COLUMNS``; exactly one is 1 in each row, and all are 0 where the due
    date is missing. Example: -7 gives due_bin_1_to_7_days_before = 1; 0 gives due_bin_on_due_date = 1; +29 gives due_bin_29_plus_days_after = 1.
    """
    d = np.asarray(days_after_due_date, dtype=np.float64)
    missing = np.zeros(len(d), dtype=bool) if is_missing is None else np.asarray(is_missing, dtype=bool)
    out = {name: ((d >= low) & (d <= high) & ~missing).astype(np.int8) for name, low, high in DUE_BINS}
    return pd.DataFrame(out)


class DueIndex:
    """The due offsets of the next doses of the series in progress of many spells, ready for fast per-day counting.

    Built from a candidates table (one row per spell and disease): the entries are the candidates whose candidate_kind is
    series_in_progress (the next dose of a series: due date = previous dose + the regimen's interval) and that have a due date.
    Dose 1 of a disease never received, comebacks and booked doses are not used: a booked dose has no usable due date (the appointment
    date is never read).
    ``features`` gives, for a list of (spell index, day) pairs, the day-dependent due-date features.
    """

    def __init__(self, spell_ids: pd.Index, candidates: pd.DataFrame, step_day: np.ndarray | None = None,
                 open_state: pd.DataFrame | None = None):
        self.spell_ids = spell_ids
        # day of each waiting period on which its candidate table was built: 0 in training, the days already waited at the origin in a test period
        self.step_day = np.zeros(len(spell_ids), dtype=np.float64) if step_day is None else np.asarray(step_day, dtype=np.float64)
        spell_index = pd.Series(np.arange(len(spell_ids)), index=spell_ids)
        cand = candidates.drop_duplicates(["spell_id", "candidate_id"])
        cand = cand[cand["spell_id"].isin(spell_ids)]
        self.candidate_count = np.zeros(len(spell_ids), dtype=np.int32)
        self.open_planned_dose_row_count = np.zeros(len(spell_ids), dtype=np.int32)
        counts = cand.groupby("spell_id").size()
        booked = cand.groupby("spell_id")["has_open_planned_dose"].sum()
        self.candidate_count[spell_index[counts.index].values] = counts.values
        self.open_planned_dose_row_count[spell_index[booked.index].values] = booked.values
        has_due = cand[(cand["candidate_kind"] == SERIES_IN_PROGRESS) & cand["days_until_due_date"].notna() & ~cand["is_interval_missing"].astype(bool)]
        idx = spell_index[has_due["spell_id"]].values.astype(np.int64)
        offset = has_due["days_until_due_date"].astype(np.int64).values + _KEY_OFFSET
        order = np.argsort(idx * _KEY_BASE + offset, kind="stable")
        self.keys = (idx * _KEY_BASE + offset)[order]
        self.n_with_due = np.bincount(idx, minlength=len(spell_ids)).astype(np.int32)
        self.start_of_spell = np.concatenate([[0], np.cumsum(self.n_with_due)])[:-1]
        if open_state is None:
            # Chain prediction: a CustomerState carries no dose rows, only its candidates; the state of the open planned-dose rows is the smallest
            # open_planned_dose_age_days over the candidates with an open row (the same value as preprocess_inputs.open_planned_doses_at;
            # the check is in tests/test_hazard_inputs.py).
            open_rows = cand[cand["has_open_planned_dose"].astype(int) == 1]
            age = open_rows.groupby("spell_id")["open_planned_dose_age_days"].min().astype("float64")
            open_state = pd.DataFrame({"spell_id": age.index, "has_open_planned_dose": True, "newest_open_planned_dose_age_days": age.values})
        state = open_state.drop_duplicates("spell_id").set_index("spell_id").reindex(spell_ids)
        self.customer_has_open_planned_dose = state["has_open_planned_dose"].fillna(False).astype(bool).astype(np.int8).to_numpy()
        self.open_planned_dose_age_at_start = state["newest_open_planned_dose_age_days"].astype("float64").fillna(0.0).astype(np.float32).to_numpy()

    def _count_within(self, base: np.ndarray, day: np.ndarray, first: np.ndarray, last: np.ndarray, width: int) -> np.ndarray:
        lo = np.searchsorted(self.keys, base + day - width, side="left")
        hi = np.searchsorted(self.keys, base + day + width, side="right")
        return np.clip(hi, first, last) - np.clip(lo, first, last)

    def features(self, spell_index: np.ndarray, day: np.ndarray) -> pd.DataFrame:
        """Day-dependent due-date features for (spell index, day) pairs.

        Output columns: days_after_due_date (the day minus the due offset of the nearest next dose of a series in progress, cut to
        -60..60; 0 when the spell has none), is_due_date_missing (1 when filled), log_abs_days_after_due_date (log of 1 plus the
        absolute distance), the nine bins ``DUE_BIN_COLUMNS``, due_dose_count_within_7_days and due_dose_count_within_28_days (doses
        due within 7 or 28 days of the day, on either side). Example: due offsets 28 and 100, day 33: days_after_due_date +5,
        log_abs_days_after_due_date 1.79, due_bin_1_to_7_days_after 1, counts 1 and 1.
        """
        spell_index = spell_index.astype(np.int64)
        day = day.astype(np.int64)
        base = spell_index * _KEY_BASE + _KEY_OFFSET
        first = self.start_of_spell[spell_index]
        last = first + self.n_with_due[spell_index]
        n7 = self._count_within(base, day, first, last, 7)
        n28 = self._count_within(base, day, first, last, 28)
        # nearest due offset: the entry just before and the entry at the insertion point of this day
        pos = np.searchsorted(self.keys, base + day, side="left")
        left_ok = pos > first
        right_ok = pos < last
        left_val = self.keys[np.clip(pos - 1, 0, max(len(self.keys) - 1, 0))] - base if len(self.keys) else np.zeros_like(day)
        right_val = self.keys[np.clip(pos, 0, max(len(self.keys) - 1, 0))] - base if len(self.keys) else np.zeros_like(day)
        d_left = np.where(left_ok, np.abs(day - left_val), np.iinfo(np.int64).max // 4)
        d_right = np.where(right_ok, np.abs(day - right_val), np.iinfo(np.int64).max // 4)
        nearest = np.where(d_left <= d_right, left_val, right_val)
        missing = (self.n_with_due[spell_index] == 0)
        distance = np.where(missing, DAYS_AFTER_DUE_DATE_FILL,
                            np.clip(day - nearest, -DAYS_AFTER_DUE_DATE_LIMIT, DAYS_AFTER_DUE_DATE_LIMIT))
        out = pd.DataFrame({
            "days_after_due_date": distance.astype(np.float32),
            "is_due_date_missing": missing.astype(np.int8),
            "log_abs_days_after_due_date": np.log1p(np.abs(distance)).astype(np.float32),
        })
        out = pd.concat([out, due_bins(distance, missing)], axis=1)
        out["due_dose_count_within_7_days"] = n7.astype(np.float32)
        out["due_dose_count_within_28_days"] = n28.astype(np.float32)
        has, age, log_age = open_planned_dose_by_day(self.customer_has_open_planned_dose[spell_index], self.open_planned_dose_age_at_start[spell_index], day,
                                                     self.step_day[spell_index])
        out["customer_has_open_planned_dose"] = has
        out["newest_open_planned_dose_age_days"] = age
        out[LOG_NEWEST_OPEN_PLANNED_DOSE_AGE] = log_age
        return out


LOG_NEWEST_OPEN_PLANNED_DOSE_AGE = "log_newest_open_planned_dose_age_days"  # date part: log(1 + age of the newest open planned-dose row)
LOG_OPEN_PLANNED_DOSE_AGE = "log_open_planned_dose_age_days"  # dose part: log(1 + age of the open planned-dose row of the candidate)


def open_planned_dose_state(dose_history: pd.DataFrame, spells: pd.DataFrame, date_column: str = "start_date") -> pd.DataFrame:
    """The open planned-dose state of each spell on its own date, from the shared function ``preprocess_inputs.open_planned_doses_at``.

    Input: the part 2 table dose_history and a table with spell_id, customer_id and the date column (the spell start date in training; the
    origin for a spell open at the origin). One call for all spells, with one date per spell.
    Output: one row per spell: spell_id, has_open_planned_dose (bool) and newest_open_planned_dose_age_days (Int64, empty when no open row),
    in the order of ``spells``. Example: a spell that starts on 2025-10-31 whose customer has open rows created 2025-10-10 and 2021-01-05 gives True, 21.
    """
    from schedpred import preprocess_inputs  # imported here to keep the import of this module light
    out = preprocess_inputs.open_planned_doses_at(dose_history, spells["customer_id"].to_numpy(), pd.to_datetime(spells[date_column]).to_numpy())
    return pd.DataFrame({"spell_id": spells["spell_id"].to_numpy(), "has_open_planned_dose": out["has_open_planned_dose"].to_numpy(),
                         "newest_open_planned_dose_age_days": out["newest_open_planned_dose_age_days"].to_numpy()})


def open_planned_dose_by_day(customer_has_open_planned_dose: np.ndarray, age_at_start_days: np.ndarray, day: np.ndarray,
                             step_day: np.ndarray | int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The open planned-dose features for a day of the waiting period: the age of the newest open planned-dose row grows by one for each day.

    An open planned-dose row is a row the system creates for every remaining dose when a customer buys a package or gets dose 1
    (used for reminders; not an appointment made by the customer). Its state is the one known on the prediction date, so no row created after it is
    used; only its age moves on with the day.
    Input: the customer_has_open_planned_dose and newest_open_planned_dose_age_days of the spells (from ``open_planned_dose_state``) and the day of each row.
    Output: (customer_has_open_planned_dose, newest_open_planned_dose_age_days, log of 1 plus that age) for the rows; 0, 0.0 and 0.0 when there is no open row.
    ``step_day`` is the day of the waiting period on which the state was taken: 0 for a training period (the prediction date is its first day) and
    the days already waited for a test period (the prediction date is the origin); ``age_at_start_days`` is the age on that prediction date.
    Example: a row created 19 days before the start gives 1, 19 and log(20) = 3.0 on day 0, and 1, 24 and log(25) = 3.2 on day 5; in a test period
    that had waited 30 days at the origin, a row aged 19 at the origin is 24 days old on day 35.
    """
    has = np.asarray(customer_has_open_planned_dose).astype(np.int8)
    moved = np.asarray(day, dtype=np.float64) - np.asarray(step_day, dtype=np.float64)  # days after the prediction date
    age = np.where(has == 1, np.maximum(np.asarray(age_at_start_days, dtype=np.float64) + moved, 0.0), 0.0)
    return has, age.astype(np.float32), np.log1p(age).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Deterministic sampling of label-0 rows
# ---------------------------------------------------------------------------------------------
def _mix(values: np.ndarray) -> np.ndarray:
    """A 64-bit integer mixing function (splitmix64 finaliser); same input, same output, on any machine."""
    z = values.astype(np.uint64)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def unit_hash(spell_hash: np.ndarray, day: np.ndarray, seed: int) -> np.ndarray:
    """A number in [0, 1) that depends only on (spell, day, seed). Used to keep label-0 rows.

    Input: one stable 64-bit hash per row's spell, the day, the seed. Output: floats in [0, 1).
    Example: the same (spell, day, seed) always gives the same number, so a run can be repeated.
    """
    with np.errstate(over="ignore"):
        mixed = _mix(spell_hash.astype(np.uint64) ^ _mix(day.astype(np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)))
    return (mixed >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def stable_hash(ids: pd.Series | pd.Index) -> np.ndarray:
    """A stable unsigned 64-bit hash of each string id (does not change between runs)."""
    return pd.util.hash_array(np.asarray(ids, dtype=object), categorize=False)


def hazard_is_validation_customer(customer_ids: pd.Series | pd.Index, share: float = HAZARD_VALIDATION_CUSTOMER_SHARE, seed: int = HAZARD_VALIDATION_CUSTOMER_SEED) -> np.ndarray:
    """Boolean array: True for the customers held out as validation (seeded hash of the customer id).

    Example: with share 0.15, about 15 of every 100 customers are True; the same id is always in the same part.
    """
    return unit_hash(stable_hash(customer_ids), np.zeros(len(customer_ids), dtype=np.int64), seed + 7919) < share


# ---------------------------------------------------------------------------------------------
# Person-day rows
# ---------------------------------------------------------------------------------------------
@dataclass
class PersonDays:
    """The person-day training table: features, label and weight, plus the row keys.

    Fields: table (DataFrame with spell_id, customer_id, day, label, sample_weight (the customer weight), no_visit_days_weight (the number of days the row stands for: 1 for a visit day), training_weight (their product), calendar, due and
    spell features, no_visit_days_weight), n_full_rows (rows the table would have without subsampling), n_label1,
    n_label0_full.
    """

    table: pd.DataFrame
    n_full_rows: int = 0
    n_label1: int = 0
    n_label0_full: int = 0
    true_no_visit_days: np.ndarray | None = None  # the true no-visit days of each weekday, before sampling (Monday = 0)


def last_day_of(duration_days: np.ndarray) -> np.ndarray:
    """Last day that has a row for each spell. Days run 1..duration (at most 730); a spell with duration 731
    ("later than two years") has rows for days 1..730, plus one for day 731 only when DAY_731_ROW is True."""
    later = LATER_DAY if DAY_731_ROW else MAX_OBSERVED_DAY
    return np.where(duration_days >= LATER_DAY, later, duration_days).astype(np.int64)


WEEK_ANCHOR = pd.Timestamp("2020-01-06")  # a Monday: blocks of 7 days from here are calendar weeks, Monday to Sunday
WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
WEEKDAY_TOLERANCE = 0.01  # a weekday whose kept weights differ from its true no-visit days by more than 1% stops the run


def no_visit_block_index(day_number: np.ndarray, block_days: int) -> np.ndarray:
    """Block number of days counted from the Monday ``WEEK_ANCHOR`` (day 0 = that Monday).

    Input: day numbers (an integer array) and the block length (7 = one calendar week, Monday to Sunday; 14 = two calendar weeks).
    Output: integer block numbers. Example: with 7, day numbers 0 to 6 (Monday to Sunday) are block 0 and 7 is block 1.
    """
    return np.floor_divide(np.asarray(day_number, dtype=np.int64), int(block_days))


def draw_no_visit_days(
    spell_hash: np.ndarray, anchor_offset: np.ndarray, first_day: np.ndarray, last_day: np.ndarray,
    block_days: int, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One kept no-visit day for each block of each spell, and the number of no-visit days it stands for.

    Input, one entry per spell: spell_hash (stable hash of the spell id), anchor_offset (days from the Monday ``WEEK_ANCHOR`` to the
    spell's start date; day j of the spell is date start + j days, so its day number is anchor_offset + j), first_day and last_day
    (the first and the last no-visit day of the spell, in days since the start; last_day < first_day means no no-visit day),
    the block length (1 keeps every day: each day is its own block) and the seed. The kept day is drawn at random with a seeded hash of the
    spell, the block and the seed (the same run keeps the same days). Rotating the weekday was dropped: it is not random, so the kept day would
    depend on the position in the waiting period, which follows the weekend habit of the visits.
    Output: (spell position, kept day, number of no-visit days of the spell in the block), one entry per spell and block.
    Example (block 7): a spell with no-visit days 1 to 99 starting on a Wednesday has a first block of 4 days (Thursday to Sunday),
    13 full weeks, and a last block of 4 days: 15 entries whose counts add up to 99.
    """
    first_day = np.asarray(first_day, dtype=np.int64)
    last_day = np.asarray(last_day, dtype=np.int64)
    anchor_offset = np.asarray(anchor_offset, dtype=np.int64)
    has_days = last_day >= first_day
    block_first = no_visit_block_index(anchor_offset + first_day, block_days)
    block_last = no_visit_block_index(anchor_offset + last_day, block_days)
    n_blocks = np.where(has_days, block_last - block_first + 1, 0)
    spell_pos = np.repeat(np.arange(len(first_day)), n_blocks)
    if len(spell_pos) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    run_start = np.repeat(np.cumsum(n_blocks) - n_blocks, n_blocks)
    offset_in_spell = np.arange(len(spell_pos)) - run_start  # 0 for the first block of the spell
    block = block_first[spell_pos] + offset_in_spell
    block_start_day = block * int(block_days) - anchor_offset[spell_pos]  # day (since the spell start) of the first day of the block
    low = np.maximum(first_day[spell_pos], block_start_day)
    high = np.minimum(last_day[spell_pos], block_start_day + int(block_days) - 1)
    count = high - low + 1
    u = unit_hash(spell_hash[spell_pos], block.astype(np.int64), seed)
    kept = low + np.minimum((u * count).astype(np.int64), count - 1)
    return spell_pos, kept.astype(np.int64), count.astype(np.int64)


def true_no_visit_days_by_weekday(anchor_offset: np.ndarray, first_day: np.ndarray, last_day: np.ndarray) -> np.ndarray:
    """The true number of no-visit days of each weekday (Monday = 0), counted over all days before any sampling.

    Input, one entry per spell: anchor_offset (days from the Monday ``WEEK_ANCHOR`` to the start date), first_day and last_day (the first
    and the last no-visit day since the start; last_day < first_day means none). Output: an integer array of 7 counts.
    Example: no-visit days 1 to 10 of a spell that starts on a Wednesday are Thursday to Saturday (twice each, days 1 to 3 and 8 to 10), Sunday,
    Monday, Tuesday and Wednesday once.
    """
    n = np.maximum(np.asarray(last_day, dtype=np.int64) - np.asarray(first_day, dtype=np.int64) + 1, 0)
    first_weekday = (np.asarray(anchor_offset, dtype=np.int64) + np.asarray(first_day, dtype=np.int64)) % 7
    full, rest = n // 7, n % 7
    out = np.zeros(7, dtype=np.int64)
    for weekday in range(7):
        out[weekday] = int((full + (((weekday - first_weekday) % 7) < rest)).sum())
    return out


def no_visit_weight_check(table: pd.DataFrame, true_days: np.ndarray) -> pd.DataFrame:
    """Compare, for each weekday, the weights of the kept no-visit rows with the true number of no-visit days, so that the weighted rows still represent every weekday.

    Input: a person-day table with the columns label, day_of_week (0 = Monday) and no_visit_days_weight, and the true counts of
    ``true_no_visit_days_by_weekday``. Output: seven rows with weekday, true_no_visit_days, kept_rows (information only: it is expected
    to be unequal), kept_weight_days (sum of no_visit_days_weight of the kept rows), difference_share = (kept_weight_days - true_no_visit_days)
    / true_no_visit_days, and outside_tolerance (the absolute difference is above ``WEEKDAY_TOLERANCE`` = 1%; then the run stops).
    Example: a weekday with 1,000 true no-visit days whose kept rows have weights adding up to 1,008 has difference_share 0.008.
    """
    zeros = table[table["label"] == 0]
    by_day = zeros.groupby(zeros["day_of_week"].astype(int))
    kept_rows = by_day.size().reindex(range(7), fill_value=0)
    kept_weight = by_day["no_visit_days_weight"].sum().reindex(range(7), fill_value=0)
    true_days = np.asarray(true_days, dtype=np.int64)
    out = pd.DataFrame({"weekday": WEEKDAY_NAMES, "true_no_visit_days": true_days, "kept_rows": kept_rows.to_numpy(),
                        "kept_weight_days": kept_weight.to_numpy()})
    out["difference_share"] = (out["kept_weight_days"] - out["true_no_visit_days"]) / out["true_no_visit_days"].clip(lower=1)
    out["outside_tolerance"] = out["difference_share"].abs() > WEEKDAY_TOLERANCE
    return out


def combine_weekday_checks(checks: list[pd.DataFrame]) -> pd.DataFrame:
    """Add the weekday checks of several groups of customers into one check of the whole table.

    Input: a list of ``no_visit_weight_check`` tables (one per group). Output: one table with the same columns, the counts summed and
    difference_share and outside_tolerance recomputed. Example: two groups with 1,002 and 1,004 kept weight days on Sunday and 1,000 true days each
    give kept 2,006, true 2,000 and difference_share 0.003.
    """
    total = checks[0][["weekday"]].copy()
    for column in ("true_no_visit_days", "kept_rows", "kept_weight_days"):
        total[column] = sum(c[column].to_numpy() for c in checks)
    total["difference_share"] = (total["kept_weight_days"] - total["true_no_visit_days"]) / total["true_no_visit_days"].clip(lower=1)
    total["outside_tolerance"] = total["difference_share"].abs() > WEEKDAY_TOLERANCE
    return total


def build_person_days(
    spells: pd.DataFrame,
    spell_feat: pd.DataFrame,
    candidates: pd.DataFrame,
    cutoff: pd.Timestamp,
    no_visit_block_days: int,
    seed: int = 0,
    chunk_spells: int = 20_000,
    open_state: pd.DataFrame | None = None,
) -> PersonDays:
    """Open training spells into person-day rows: every visit day, and one no-visit day for each calendar-week block.

    Input: spells (clause 3.3; only rows with split == "train" are used; the column days_before_training_start, when present, is
    2023-11-01 minus the start date in days for a spell that began before the training window, else 0; the rows start at day
    days_before_training_start + 1), the spell features, the candidates table, the cut-off date (the forecast origin; required, no default), the block
    length in days (7 or 14; 1 keeps every day) and the seed. Output: a PersonDays object. The table has the visit day with label 1 (weight = spell weight) and, for each block, one
    no-visit day with label 0 and training_weight = sample_weight times no_visit_days_weight, the number of no-visit days of the spell in the block.
    Rules
    * day j has date start_date + j days; rows exist for days days_before_training_start + 1 .. last day (days_before_training_start is 0 when absent);
    * a spell with duration 731 ("later") has rows for days 1..730 with label 0, and a day-731 row only if DAY_731_ROW is True (label = event);
    * a spell that would reach a date after the cut-off is cut at the cut-off (its label is 0);
    * the no-visit days of a spell stop the day before its visit (a spell without a visit: its last day), so the first and last blocks may be partial;
    * the features of the spell use only what is known at its start date; ``open_state`` (from ``open_planned_dose_state``, one row per spell) gives the
      open planned-dose state, and without it the state is taken from the candidates table.
    Example: a spell that starts on a Wednesday and has its visit on day 100 has 99 no-visit days: a first block of 4 days (weight 4 times
    the spell weight), 13 full weeks (weight 7), a last block of 4 days (weight 4) and the visit day, 16 rows in all instead of 100.
    """
    train = spells[spells["split"] == "train"].reset_index(drop=True)
    cutoff = pd.Timestamp(cutoff)
    start = pd.to_datetime(train["start_date"])
    # cut spells at the cut-off date
    days_to_cutoff = (cutoff - start).dt.days.to_numpy()
    duration = train["duration_days"].to_numpy().astype(np.int64)
    event = train["event"].to_numpy().astype(np.int64)
    cut = duration > days_to_cutoff
    duration = np.where(cut, np.minimum(duration, days_to_cutoff), duration)
    event = np.where(cut, 0, event)
    days_before_training_start = train["days_before_training_start"].to_numpy().astype(np.int64) if "days_before_training_start" in train.columns else np.zeros(len(train), dtype=np.int64)
    first_day = np.maximum(days_before_training_start, 0) + 1  # the first observed day of each spell
    last_day = last_day_of(duration)
    valid = last_day >= first_day  # a spell that ends before it is observed has no rows
    has_visit = valid & (event == 1)
    no_visit_last = np.where(has_visit, last_day - 1, last_day)  # the visit day is its own row with label 1
    spell_hash = stable_hash(train["spell_id"])
    anchor_offset = (start - WEEK_ANCHOR).dt.days.to_numpy().astype(np.int64)
    due_index = DueIndex(pd.Index(train["spell_id"]), candidates, open_state=open_state)
    feat = spell_feat.set_index("spell_id").loc[train["spell_id"]].reset_index()
    weight_of = train["sample_weight"].to_numpy().astype(np.float64)

    n_full = int(np.where(valid, last_day - first_day + 1, 0).sum())
    pieces = []
    for first in range(0, len(train), chunk_spells):
        sl = slice(first, first + chunk_spells)
        positions = np.arange(first, min(first + chunk_spells, len(train)))
        # the no-visit days: one per spell and block
        pos0, day0, count0 = draw_no_visit_days(spell_hash[sl], anchor_offset[sl], first_day[sl], np.where(valid[sl], no_visit_last[sl], 0),
                                                no_visit_block_days, seed)
        # the visit days: one per spell that ends with a visit
        visit_local = np.flatnonzero(has_visit[sl])
        spell_pos = np.concatenate([positions[pos0], positions[visit_local]])
        day = np.concatenate([day0, last_day[sl][visit_local]])
        label = np.concatenate([np.zeros(len(pos0), dtype=np.int8), np.ones(len(visit_local), dtype=np.int8)])
        day_count = np.concatenate([count0, np.ones(len(visit_local), dtype=np.int64)])
        if len(spell_pos) == 0:
            continue
        sample_weight = weight_of[spell_pos]
        training_weight = sample_weight * day_count  # the weight of the row in both fits: the customer weight times the days the row stands for
        rows = pd.DataFrame({
            "spell_id": train["spell_id"].to_numpy()[spell_pos],
            "customer_id": train["customer_id"].to_numpy()[spell_pos],
            "day": day.astype(np.int32),
            "label": label,
            "sample_weight": sample_weight.astype(np.float32),
            "training_weight": training_weight.astype(np.float32),
            "no_visit_days_weight": day_count.astype(np.int32),
        })
        rows = pd.concat([rows.reset_index(drop=True), hazard_calendar_features_of_dates(
            start.to_numpy()[spell_pos] + (np.minimum(day, MAX_OBSERVED_DAY) * np.timedelta64(1, "D")))], axis=1)
        rows = pd.concat([rows, due_index.features(spell_pos, day).reset_index(drop=True)], axis=1)
        spell_part = feat.iloc[spell_pos].reset_index(drop=True).drop(columns=["spell_id", "customer_id", "start_date"])
        spell_part["candidate_count"] = due_index.candidate_count[spell_pos].astype(np.float32)
        spell_part["open_planned_dose_count"] = due_index.open_planned_dose_row_count[spell_pos].astype(np.float32)
        rows = pd.concat([rows, spell_part], axis=1)
        rows["age_at_day_months"] = (rows["age_at_spell_start_months"] + rows["day"] / DAYS_PER_MONTH).astype(np.float32)
        pieces.append(rows)
    table = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    n_label1 = int(has_visit.sum())
    true_days = true_no_visit_days_by_weekday(anchor_offset, first_day, np.where(valid, no_visit_last, 0))
    return PersonDays(table=table, n_full_rows=n_full, n_label1=n_label1, n_label0_full=n_full - n_label1, true_no_visit_days=true_days)


# ---------------------------------------------------------------------------------------------
# Visit-candidate rows (the dose part)
# ---------------------------------------------------------------------------------------------
# disease-level features of a candidate from the history before the prediction date
CANDIDATE_HISTORY_COLUMNS = ("is_completed_regimen", "n_doses_received", "days_since_last_dose", "is_within_launched_age_range",
                             "is_older_than_every_max_age", "has_waiting_time_regimen", "waiting_time_end_date")


def candidate_level(candidates: pd.DataFrame) -> pd.DataFrame:
    """One row per (spell, candidate dose): the disease rows of a combination vaccine are merged.

    Input: candidates (clause 3.4, one row per disease). Output: one row per spell_id and candidate_id with
    n_diseases, diseases (a tuple), regimen_id, dose_no, candidate_kind, has_open_planned_dose, open_planned_dose_age_days, days_until_due_date, is_interval_missing,
    is_given_at_next_visit (only when the input has it). Example: a 6-in-1 dose with 6 disease rows becomes one row with n_diseases 6.
    """
    keys = ["spell_id", "candidate_id"]
    ordered = candidates.sort_values(keys + ["disease"], kind="stable")
    grouped = ordered.groupby(keys, sort=False)
    out = grouped.agg(
        regimen_id=("regimen_id", "first"), dose_no=("dose_no", "first"), candidate_kind=("candidate_kind", "first"),
        has_open_planned_dose=("has_open_planned_dose", "first"), open_planned_dose_age_days=("open_planned_dose_age_days", "first"), days_until_due_date=("days_until_due_date", "first"), is_interval_missing=("is_interval_missing", "first"),
        n_diseases=("disease", "size"), diseases=("disease", tuple),
        **{c: (c, "first") for c in CANDIDATE_HISTORY_COLUMNS if c in candidates.columns},
        **({"is_given_at_next_visit": ("is_given_at_next_visit", "max")} if "is_given_at_next_visit" in candidates.columns else {}),
    ).reset_index()
    return out


def candidate_history_features(cand_level: pd.DataFrame, visit_date: pd.Series | np.ndarray, visit_day: pd.Series | np.ndarray) -> pd.DataFrame:
    """The disease-level history features of a candidate (columns of the final candidate table, clause 3.4), as numbers without missing values.

    Input: candidate-level rows, the visit date and the visit day of each row (the prediction date is the visit date minus the visit day). Output: is_completed_regimen,
    n_doses_received, days_since_last_dose (counted by ``preprocess_inputs`` to the prediction date; 0 when the disease was never received, which
    n_doses_received = 0 tells), is_within_launched_age_range, is_older_than_every_max_age, has_waiting_time_regimen and
    days_until_waiting_time_end (the waiting-time end date minus the prediction date; 0 when there is none, which has_waiting_time_regimen = 0 tells).
    A column that the table does not have gives 0. Example: a disease received 2 times, the last dose 30 days before the prediction date, gives 2 and 30.
    """
    n = len(cand_level)
    def number(name: str) -> np.ndarray:
        if name not in cand_level.columns:
            return np.zeros(n, dtype=np.float32)
        return pd.to_numeric(cand_level[name].astype("float64") if cand_level[name].dtype == bool else cand_level[name], errors="coerce").fillna(0.0).to_numpy().astype(np.float32)
    prediction_date = pd.to_datetime(pd.Series(np.asarray(visit_date))).reset_index(drop=True) - pd.to_timedelta(np.asarray(visit_day, dtype="float64"), unit="D")
    if "waiting_time_end_date" in cand_level.columns:
        end = pd.to_datetime(cand_level["waiting_time_end_date"]).reset_index(drop=True)
        until_end = (end - prediction_date.dt.normalize()).dt.days.fillna(0.0).to_numpy().astype(np.float32)
    else:
        until_end = np.zeros(n, dtype=np.float32)
    return pd.DataFrame({
        "is_completed_regimen": number("is_completed_regimen"), "n_doses_received": number("n_doses_received"),
        "days_since_last_dose": number("days_since_last_dose"), "is_within_launched_age_range": number("is_within_launched_age_range"),
        "is_older_than_every_max_age": number("is_older_than_every_max_age"), "has_waiting_time_regimen": number("has_waiting_time_regimen"),
        "days_until_waiting_time_end": until_end})


def candidate_features(cand_level: pd.DataFrame, visit_day: pd.Series | np.ndarray, visit_date: pd.Series | np.ndarray) -> pd.DataFrame:
    """Features of candidate doses at a visit day (the dose part).

    Input: candidate-level rows, the visit day (days since the spell start) and the visit date of each row.
    Output: DataFrame with days_after_due_date (visit day minus due offset; fill value and is_due_date_missing = 1 when
    the due date is unknown), has_open_planned_dose, open_planned_dose_age_days (0 when there is no open planned-dose row), dose_no, n_diseases, candidate_kind and the calendar features of the visit date.
    Example: due offset 28, visit on day 33: days_after_due_date = +5.
    """
    visit_day = np.asarray(visit_day)
    due = cand_level["days_until_due_date"].to_numpy(dtype="float64")
    missing = np.isnan(due) | cand_level["is_interval_missing"].astype(bool).to_numpy()
    distance = np.where(missing, DAYS_AFTER_DUE_DATE_FILL,
                        np.clip(visit_day - np.where(missing, 0.0, due), -DAYS_AFTER_DUE_DATE_LIMIT, DAYS_AFTER_DUE_DATE_LIMIT))
    out = pd.DataFrame({
        "days_after_due_date": distance.astype(np.float32),
        "is_due_date_missing": missing.astype(np.int8),
        "log_abs_days_after_due_date": np.log1p(np.abs(distance)).astype(np.float32),
        "has_open_planned_dose": cand_level["has_open_planned_dose"].to_numpy().astype(np.float32),
        # days since the open planned-dose row of this disease was created; 0 when there is none (has_open_planned_dose = 0 says it is a fill)
        "open_planned_dose_age_days": pd.to_numeric(cand_level["open_planned_dose_age_days"], errors="coerce").fillna(0.0).to_numpy().astype(np.float32),
        LOG_OPEN_PLANNED_DOSE_AGE: np.log1p(pd.to_numeric(cand_level["open_planned_dose_age_days"], errors="coerce").fillna(0.0).to_numpy()).astype(np.float32),
        "dose_no": cand_level["dose_no"].to_numpy().astype(np.float32),
        "n_diseases": cand_level["n_diseases"].to_numpy().astype(np.float32),
        "candidate_kind": cand_level["candidate_kind"].to_numpy(),
    })
    out = pd.concat([out, due_bins(distance, missing)], axis=1)
    out = pd.concat([out, candidate_history_features(cand_level, visit_date, visit_day)], axis=1)
    return pd.concat([out, hazard_calendar_features_of_dates(visit_date).reset_index(drop=True)], axis=1)


def build_candidate_rows(spells: pd.DataFrame, spell_feat: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """Rows for the dose part: every candidate dose of every training spell that ends with a visit.

    Input: spells, the spell features, candidates (with the column is_given_at_next_visit). Output: DataFrame with
    spell_id, customer_id, sample_weight, is_given_at_next_visit, the candidate features at the visit day (the spell's last day)
    and the spell features. Only spells with split == "train" and event == 1 are used (the dose at a
    censored spell is not observed). Example: a spell that ends on day 33 with candidates due on day 28
    (given) and day 90 (not given) gives two rows, days_after_due_date +5 with is_given_at_next_visit 1 and -57 with is_given_at_next_visit 0.
    """
    ended = spells[(spells["split"] == "train") & (spells["event"] == 1)]
    cand = candidate_level(candidates[candidates["spell_id"].isin(ended["spell_id"])])
    cand = cand.merge(ended[["spell_id", "customer_id", "start_date", "end_date", "duration_days", "sample_weight"]], on="spell_id", how="inner")
    feats = candidate_features(cand, cand["duration_days"].to_numpy(), cand["end_date"])
    spell_part = cand[["spell_id"]].merge(spell_feat.drop(columns=["customer_id", "start_date"]), on="spell_id", how="left").drop(columns=["spell_id"])
    out = pd.concat([cand[["spell_id", "customer_id", "candidate_id", "sample_weight", "is_given_at_next_visit", "diseases"]].reset_index(drop=True), feats, spell_part.reset_index(drop=True)], axis=1)
    out["age_at_day_months"] = (out["age_at_spell_start_months"] + cand["duration_days"].to_numpy() / DAYS_PER_MONTH).astype(np.float32)
    return out


# ---------------------------------------------------------------------------------------------
# Scaling and one-hot encoding fitted on training rows only
# ---------------------------------------------------------------------------------------------
DATE_NUMERIC = ["days_after_tet", "is_tet_holiday", "is_public_holiday", "days_after_due_date", "is_due_date_missing", "log_abs_days_after_due_date",
                *DUE_BIN_COLUMNS, "due_dose_count_within_7_days", "due_dose_count_within_28_days", "customer_has_open_planned_dose", "newest_open_planned_dose_age_days", LOG_NEWEST_OPEN_PLANNED_DOSE_AGE, "candidate_count", "open_planned_dose_count", "age_at_day_months", "age_at_first_visit_months",
                "has_no_history", *HISTORY_COLUMNS, "past_switch_count", "mean_past_delay_days", "is_past_delay_missing"]
DATE_CATEGORICAL = ["sex", "day_of_week", "month"]
DOSE_NUMERIC = ["days_after_due_date", "is_due_date_missing", "log_abs_days_after_due_date", *DUE_BIN_COLUMNS, "has_open_planned_dose", "open_planned_dose_age_days", LOG_OPEN_PLANNED_DOSE_AGE,
                "is_completed_regimen", "n_doses_received", "days_since_last_dose", "is_within_launched_age_range", "is_older_than_every_max_age",
                "has_waiting_time_regimen", "days_until_waiting_time_end", "dose_no", "n_diseases", "days_after_tet", "is_tet_holiday",
                "is_public_holiday", "age_at_day_months", "age_at_first_visit_months", "has_no_history", *HISTORY_COLUMNS,
                "past_switch_count", "mean_past_delay_days", "is_past_delay_missing"]
DOSE_CATEGORICAL = ["candidate_kind", "sex", "day_of_week", "month"]


class WeightedMoments:
    """Weighted mean and variance of several columns, built group by group (the parallel update of Chan et al.).

    Input to ``add``: the values of one group (rows by columns, float64) and the weight of each row. The result after all groups
    equals the one-pass weighted mean and variance up to rounding of the last digits, without holding every row in memory.
    Output: ``total`` (sum of weights), ``mean`` and ``variance`` (arrays, one value per column; variance = sum of weight times squared
    deviation, divided by total, as in ``HazardPreprocessor.fit``). Example: the values 1, 2 (weight 1) and then 3, 4 (weight 1) give mean 2.5, variance 1.25.
    """

    def __init__(self, n_columns: int):
        self.total = 0.0
        self.mean = np.zeros(n_columns, dtype=np.float64)
        self.m2 = np.zeros(n_columns, dtype=np.float64)

    def add(self, values: np.ndarray, weight: np.ndarray) -> None:
        """Merge one group: values (rows by columns), weight (rows)."""
        w = np.asarray(weight, dtype=np.float64)
        group_total = float(w.sum())
        if group_total <= 0.0:
            return
        group_mean = (values * w[:, None]).sum(axis=0) / group_total
        group_m2 = (((values - group_mean) ** 2) * w[:, None]).sum(axis=0)
        new_total = self.total + group_total
        delta = group_mean - self.mean
        self.mean = self.mean + delta * (group_total / new_total)
        self.m2 = self.m2 + group_m2 + delta ** 2 * (self.total * group_total / new_total)
        self.total = new_total

    @property
    def variance(self) -> np.ndarray:
        """Weighted variance of each column (divided by the total weight)."""
        return self.m2 / self.total


@dataclass
class HazardPreprocessor:
    """Scaling, one-hot encoding and the day spline, fitted on training rows only (clause 4.1).

    Fields: numeric (columns that are centred and scaled), categorical (columns that are one-hot encoded),
    use_spline (add the day spline columns; true for the date part), means and stds (learned), categories
    (learned, per categorical column), diseases (learned list for the dose part; empty for the date part).
    A category not seen in training gets all zeros in its one-hot columns. ``fit`` and ``transform`` are
    kept apart so the same object serves training rows and prediction rows; ``save`` and ``load`` write it
    as JSON next to the run's results.
    Example: age_at_day_months with training mean 40 and standard deviation 20: the value 24 becomes -0.8.
    """

    numeric: list[str]
    categorical: list[str]
    use_spline: bool = False
    use_diseases: bool = False
    means: dict = field(default_factory=dict)
    stds: dict = field(default_factory=dict)
    categories: dict = field(default_factory=dict)
    diseases: list = field(default_factory=list)
    column_names: list = field(default_factory=list)

    def fit(self, rows: pd.DataFrame, weight: np.ndarray | None = None) -> "HazardPreprocessor":
        """Learn means, standard deviations and categories from training rows. Input: rows, optional weights."""
        w = np.ones(len(rows)) if weight is None else np.asarray(weight, dtype=np.float64)
        total = w.sum()
        for name in self.numeric:
            values = rows[name].to_numpy(dtype=np.float64)
            mean = float((values * w).sum() / total)
            var = float((((values - mean) ** 2) * w).sum() / total)
            self.means[name] = mean
            self.stds[name] = float(np.sqrt(var)) if var > 1e-12 else 1.0
        for name in self.categorical:
            self.categories[name] = sorted(pd.Series(rows[name]).astype(str).unique().tolist())
        if self.use_diseases:
            self.diseases = sorted({d for tup in rows["diseases"] for d in tup})
        self.column_names = self._names()
        return self

    def fit_from_sums(self, moments: "WeightedMoments", categories: dict, diseases=None) -> "HazardPreprocessor":
        """Learn the scaling from group-by-group sums instead of one table (the date part, and the dose part with ``diseases``, the diseases seen in any group).

        Input: ``moments`` over the numeric columns in the order of ``self.numeric``, and ``categories`` (column name to the category values seen
        in any group). Output: the fitted object, with the same means, standard deviations, categories and column names as ``fit`` on all rows
        (means and deviations up to rounding of the last digits). Example: two groups of rows give the same scaled column as one table.
        """
        variance = moments.variance
        for i, name in enumerate(self.numeric):
            self.means[name] = float(moments.mean[i])
            self.stds[name] = float(np.sqrt(variance[i])) if variance[i] > 1e-12 else 1.0
        for name in self.categorical:
            self.categories[name] = sorted(set(categories[name]))
        if self.use_diseases:
            self.diseases = sorted(set(diseases or []))
        self.column_names = self._names()
        return self

    def _names(self) -> list[str]:
        names = list(self.numeric)
        if self.use_spline:
            names += list(day_spline_basis(np.array([1])).columns)
        for name in self.categorical:
            names += [f"{name}={c}" for c in self.categories[name]]
        if self.use_diseases:
            names += [f"disease={d}" for d in self.diseases]
        return names

    def transform(self, rows: pd.DataFrame) -> np.ndarray:
        """Turn rows into a float32 matrix (rows by len(column_names)). Rows must contain the fitted columns
        and, for the date part, a column day. Missing numeric values are not allowed (they raise an error)."""
        parts = []
        numeric = np.empty((len(rows), len(self.numeric)), dtype=np.float32)
        for i, name in enumerate(self.numeric):
            values = rows[name].to_numpy(dtype=np.float64)
            if np.isnan(values).any():
                raise ValueError(f"column {name} has missing values; fill them before the transform")
            numeric[:, i] = (values - self.means[name]) / self.stds[name]
        parts.append(numeric)
        if self.use_spline:
            parts.append(day_spline_basis(rows["day"].to_numpy()).to_numpy(dtype=np.float32))
        for name in self.categorical:
            column = pd.Series(rows[name]).astype(str).to_numpy()
            block = np.zeros((len(rows), len(self.categories[name])), dtype=np.float32)
            for j, category in enumerate(self.categories[name]):
                block[:, j] = column == category
            parts.append(block)
        if self.use_diseases:
            block = np.zeros((len(rows), len(self.diseases)), dtype=np.float32)
            index = {d: j for j, d in enumerate(self.diseases)}
            lengths = np.fromiter((len(t) for t in rows["diseases"]), dtype=np.int64, count=len(rows))
            flat = [index.get(d, -1) for t in rows["diseases"] for d in t]
            row_of = np.repeat(np.arange(len(rows)), lengths)
            flat = np.asarray(flat, dtype=np.int64)
            keep = flat >= 0
            block[row_of[keep], flat[keep]] = 1.0
            parts.append(block)
        return np.concatenate(parts, axis=1)

    def save(self, path: Path) -> None:
        """Write the fitted preprocessor as JSON. Input: a file path."""
        data = {"numeric": self.numeric, "categorical": self.categorical, "use_spline": self.use_spline,
                "use_diseases": self.use_diseases, "means": self.means, "stds": self.stds,
                "categories": self.categories, "diseases": self.diseases, "column_names": self.column_names}
        Path(path).write_text(json.dumps(data, indent=1))

    @staticmethod
    def load(path: Path) -> "HazardPreprocessor":
        """Read a preprocessor saved by ``save``. Input: a file path. Output: the fitted object."""
        data = json.loads(Path(path).read_text())
        return HazardPreprocessor(**data)


# ---------------------------------------------------------------------------------------------
# Anonymous numeric inputs of the date part (the Mac builds them, the cluster fits on them)
# ---------------------------------------------------------------------------------------------
ANONYMOUS_FORBIDDEN_COLUMNS = ("customer_id", "spell_id", "start_date", "end_date", "visit_date", "center_id", "price")


def write_anonymous_date_inputs(folder: Path, matrix: np.ndarray, label: np.ndarray, weight: np.ndarray,
                                preprocessor: "HazardPreprocessor", settings: dict, shuffle_seed: int = 0) -> dict:
    """Write the numbers the date part is fitted on: a float32 matrix, 0/1 labels, weights, the scaling (JSON) and a manifest.

    Input: the folder, the matrix, label and weight (one row per kept person-day), the fitted preprocessor, a dictionary of settings
    (block length, seed, origin; numbers and words only) and a seed. The rows are put in a seeded random order, so the order
    of the rows tells nothing about customers or time. No customer id, date, price or center name is written: the matrix holds scaled
    numbers, and the preprocessor holds means, standard deviations and category names (weekday, month, sex). Output: the manifest
    (rows, columns, column names, settings), also written as manifest.json. Example: 1,790,000 rows by 64 columns give date_matrix.npy of about 0.46 GB.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(shuffle_seed).permutation(len(matrix))
    np.save(folder / "date_matrix.npy", np.ascontiguousarray(matrix[order], dtype=np.float32))
    np.save(folder / "date_label.npy", np.asarray(label)[order].astype(np.int8))
    np.save(folder / "date_training_weight.npy", np.asarray(weight)[order].astype(np.float32))
    return write_anonymous_date_metadata(folder, preprocessor, settings, len(matrix), matrix.shape[1], shuffle_seed)


def write_anonymous_date_metadata(folder: Path, preprocessor: "HazardPreprocessor", settings: dict, rows: int, columns: int, shuffle_seed: int) -> dict:
    """Write date_preprocessor.json and manifest.json of the anonymous inputs and check that no forbidden column name is in them.

    Input: the folder, the fitted preprocessor, the settings (numbers and words only), the number of rows and columns of the matrix and the
    shuffle seed. Output: the manifest. Used by ``write_anonymous_date_inputs`` and by the build by groups of customers.
    """
    folder = Path(folder)
    preprocessor.save(folder / "date_preprocessor.json")
    manifest = {"rows": int(rows), "columns": int(columns), "column_names": list(preprocessor.column_names),
                "shuffle_seed": int(shuffle_seed), **settings}
    bad = [name for name in preprocessor.column_names if name in ANONYMOUS_FORBIDDEN_COLUMNS]
    if bad:
        raise ValueError(f"the anonymous inputs must not hold the columns {bad}")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def scan_anonymous_folder(folder: Path, identifier_values=None, max_identifiers: int = 20_000) -> dict:
    """Check a folder of anonymous inputs before it is handed to the Cluster runner.

    Input: the folder and optionally real identifiers (customer ids, spell ids) that must appear nowhere. Output: a dictionary with ok (True when
    nothing was found), size_bytes, files (name and size), numeric_only (every .npy file holds numbers or booleans) and problems (a list of what was
    found). Checked: no .npy file of a text or object type; no forbidden column name (customer_id, spell_id, dates, center, price) as a word in a
    .json or .csv file; none of the first ``max_identifiers`` identifiers inside any text file. Example: a folder written by
    ``write_anonymous_date_inputs`` with a manifest, a preprocessor file and three .npy arrays gives ok True.
    """
    import re
    folder = Path(folder)
    files, problems, size = [], [], 0
    ids = [str(v) for v in list(identifier_values)[:max_identifiers]] if identifier_values is not None else []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        n = path.stat().st_size
        size += n
        files.append({"name": str(path.relative_to(folder)), "size_bytes": int(n)})
        if path.suffix == ".npy":
            kind = np.load(path, mmap_mode="r", allow_pickle=False).dtype.kind
            if kind not in "biuf":
                problems.append(f"{path.name}: array of type kind '{kind}', not numbers")
        elif path.suffix in (".json", ".csv", ".txt"):
            text = path.read_text(errors="ignore")
            for name in ANONYMOUS_FORBIDDEN_COLUMNS:
                if re.search(r"(?<![A-Za-z_])" + re.escape(name) + r"(?![A-Za-z_])", text):
                    problems.append(f"{path.name}: the word {name}")
            hit = next((i for i in ids if i in text), None)
            if hit is not None:
                problems.append(f"{path.name}: an identifier of the data appears in the text")
        else:
            problems.append(f"{path.name}: a file type that is not expected in the anonymous inputs")
    return {"ok": not problems, "size_bytes": int(size), "files": files, "numeric_only": not any("not numbers" in x for x in problems), "problems": problems}


def read_anonymous_date_inputs(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, "HazardPreprocessor", dict]:
    """Read what ``write_anonymous_date_inputs`` wrote. Output: (matrix, label, weight, preprocessor, manifest); the three arrays have the same length."""
    folder = Path(folder)
    matrix = np.load(folder / "date_matrix.npy")
    label = np.load(folder / "date_label.npy")
    weight = np.load(folder / "date_training_weight.npy")
    manifest = json.loads((folder / "manifest.json").read_text())
    if not (len(matrix) == len(label) == len(weight) == manifest["rows"]):
        raise ValueError("the files of the anonymous inputs do not have the same number of rows")
    return matrix, label, weight, HazardPreprocessor.load(folder / "date_preprocessor.json"), manifest


def date_preprocessor() -> HazardPreprocessor:
    """An empty preprocessor for the date part (person-day rows)."""
    return HazardPreprocessor(numeric=list(DATE_NUMERIC), categorical=list(DATE_CATEGORICAL), use_spline=True)


def dose_preprocessor() -> HazardPreprocessor:
    """An empty preprocessor for the dose part (visit-candidate rows)."""
    return HazardPreprocessor(numeric=list(DOSE_NUMERIC), categorical=list(DOSE_CATEGORICAL), use_diseases=True)
