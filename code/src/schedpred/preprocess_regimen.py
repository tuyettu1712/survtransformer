"""Cleaning of the regimen table (module preprocess).

The delivered regimen table gives, for each regimen and dose number, the interval in days to the
next dose. This file checks that unit, finds the last dose of each regimen, flags doses whose
interval is empty or zero, and removes duplicate rows.

Rules:
- No unit conversion: the interval is already in days for every interval type.
- The last dose of a regimen is its highest dose_no, not n_doses.
- Before the last dose, an interval of 0 means the next dose is given the same day (is_next_dose_same_day).
- Before the last dose, an empty interval means "interval unknown" (is_interval_missing); no due date is
  ever made up. On the last dose an empty interval is normal and gets no flag.
- Rows with the same regimen_id and dose_no are reduced to the first one; the count is logged.

All functions are pure.
"""

from __future__ import annotations

import pandas as pd

from schedpred import config

FLAG_COLUMNS = ("is_last_dose", "is_interval_missing", "is_next_dose_same_day")


def clean_regimen(regimen: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Remove duplicate (regimen_id, dose_no) rows and compute the interval flags.

    Input: the renamed regimen table (columns regimen_id, dose_no, interval_days, ...).
    Output: (the table without duplicates, a flag table with one row per regimen_id and dose_no and the
    columns is_last_dose, is_interval_missing, is_next_dose_same_day, the notes for the log).
    Example: a regimen with doses 1, 2, 3 and intervals 30, empty, empty: dose 2 gets is_interval_missing,
    dose 3 (the last) gets no flag.
    """
    before = len(regimen)
    clean = regimen.drop_duplicates(subset=["regimen_id", "dose_no"], keep="first").reset_index(drop=True)
    notes = [f"{before - len(clean)} duplicate (regimen_id, dose_no) rows removed (first row kept)"]
    last = clean.groupby("regimen_id")["dose_no"].transform("max")
    is_last = clean["dose_no"].eq(last)
    interval = pd.to_numeric(clean["interval_days"], errors="coerce")
    flags = pd.DataFrame({
        "regimen_id": clean["regimen_id"], "dose_no": clean["dose_no"], "is_last_dose": is_last,
        "is_interval_missing": ((~is_last) & interval.isna()).astype(bool),
        "is_next_dose_same_day": ((~is_last) & interval.eq(0).fillna(False)).astype(bool),
    })
    return clean, flags, notes


def attach_interval_flags(dose_history: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Add is_interval_missing and is_next_dose_same_day to every dose, from its regimen and dose number.

    A dose whose (regimen_id, dose_no) is not in the flag table gets False. Row count never changes
    because the flag table has one row per key.
    Example: a dose of regimen 470, dose 1 (interval 0 before the last dose) gets is_next_dose_same_day = True.
    """
    cols = ["regimen_id", "dose_no", "is_interval_missing", "is_next_dose_same_day"]
    out = dose_history.drop(columns=[c for c in cols[2:] if c in dose_history], errors="ignore").merge(
        flags[cols], on=["regimen_id", "dose_no"], how="left")
    for c in cols[2:]:
        out[c] = out[c].fillna(False).astype(bool)
    assert len(out) == len(dose_history)
    return out


def check_interval_unit(regimen: pd.DataFrame, dose_history: pd.DataFrame) -> pd.DataFrame:
    """Compare the interval in the table with the real days between consecutive doses given at the provider.

    Input: regimen (interval_days, interval_type) and dose_history (patient_regimen_id, regimen_id, dose_no,
    completed_on, source). Output: one row per interval_type with the number of pairs, the median real gap,
    the median of real gap divided by the table value, and the share of pairs whose gap is within 0.5 to 3
    times the value read as days, as months (30 days) and as years (365 days).
    Example: type 2 with value 90 and a median gap of 105 days gives a ratio near 1.1 (days, not months).
    """
    given = dose_history[dose_history["source"].eq("internal") & dose_history["completed_on"].notna()]
    given = given[["patient_regimen_id", "dose_no", "completed_on"]].drop_duplicates(["patient_regimen_id", "dose_no"])
    nxt = given.assign(dose_no=given["dose_no"] - 1).rename(columns={"completed_on": "next_on"})
    pairs = given.merge(nxt, on=["patient_regimen_id", "dose_no"])
    pairs["gap"] = (pairs["next_on"] - pairs["completed_on"]).dt.days
    reg = dose_history[["patient_regimen_id", "regimen_id"]].drop_duplicates("patient_regimen_id")
    pairs = pairs.merge(reg, on="patient_regimen_id").merge(
        regimen[["regimen_id", "dose_no", "interval_days", "interval_type"]], on=["regimen_id", "dose_no"])
    pairs = pairs[pairs["interval_days"] > 0]
    ratio = pairs["gap"] / pairs["interval_days"]

    def share(factor):
        r = pairs["gap"] / (pairs["interval_days"] * factor)
        return r.between(0.5, 3)

    out = pairs.assign(ratio=ratio, as_days=share(1), as_months=share(30), as_years=share(365)).groupby(
        "interval_type").agg(pairs=("gap", "size"), median_gap=("gap", "median"), median_ratio=("ratio", "median"),
                             share_days=("as_days", "mean"), share_months=("as_months", "mean"),
                             share_years=("as_years", "mean"))
    return out.reset_index()


def vietnam_day(timestamps: pd.Series) -> pd.Series:
    """The calendar day in Vietnam (UTC+7) of UTC timestamps. A timestamp without a time zone is read as UTC, as the cleaning
    stores it. Example: 2025-09-17 18:30 UTC -> 2025-09-18."""
    ts = pd.to_datetime(timestamps)
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return (ts + config.VIETNAM_UTC_OFFSET).dt.normalize()


def cap_max_age(table: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Replace every max_age_days above config.MAX_AGE_LIMIT_DAYS (110 years) by config.NO_MAX_AGE_DAYS (150 years).

    Input: a table with max_age_days (the regimen or the dose table). Output: (the table, the number of rows changed).
    Example: 99,999 and 266,633 days both become 54,750; 36,525 days stays.
    """
    out = table.copy()
    over = pd.to_numeric(out["max_age_days"], errors="coerce").gt(config.MAX_AGE_LIMIT_DAYS).fillna(False).to_numpy(bool)
    # 54,750 days (150 years) stands for "no maximum age": delivered values above 110 years mean no limit, and one fixed
    # value avoids empty cells.
    out.loc[over, "max_age_days"] = config.NO_MAX_AGE_DAYS
    return out, int(over.sum())


def derive_use_dates(regimen: pd.DataFrame, dose_history: pd.DataFrame,
                     extraction_date: pd.Timestamp = config.EXTRACTION_DATE) -> pd.DataFrame:
    """The first and last use date of every regimen (the one place where they are made). No date is left empty.

    regimen_first_use_date = the EARLIEST of (a) the delivered regimen_first_use_date, (b) the earliest given date of a provider dose
    (source internal) of the regimen among all customers and (c) the Vietnam day of regimen_created_at.
    regimen_last_use_date: for a regimen still in use at the extraction (is_active true), config.NO_STOP_DATE (2099-12-31); for a
    stopped regimen, the LATER of the delivered regimen_last_use_date and the latest such given date PLUS ONE DAY (a regimen is still in
    use on the day of its last provider dose, because it is in use while first <= d < last), or the extraction date when neither exists.
    The whole period is used, with no cut-off: it is the launch plan, known in advance.
    Input: the regimen table (regimen_id, is_active, regimen_created_at and the delivered dates, empty allowed) and the dose table of
    part 2. Output: the regimen table with the two columns replaced. Examples: regimen 306 (stopped) delivered first use 2020-08-27,
    first provider dose 2019-11-18, created 2019-11-16: first use 2019-11-16; regimen 555 (stopped, no date, no dose, created
    2025-09-17): first use 2025-09-17, last use 2026-12-10.
    """
    given = dose_history[dose_history["source"].eq("internal") & dose_history["completed_on"].notna()]
    seen = given.assign(day=given["completed_on"].dt.normalize()).groupby("regimen_id")["day"].agg(first_seen="min", last_seen="max")
    out = regimen.copy()
    empty = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    first = pd.to_datetime(out["regimen_first_use_date"]) if "regimen_first_use_date" in out else empty
    last = pd.to_datetime(out["regimen_last_use_date"]) if "regimen_last_use_date" in out else empty
    created = vietnam_day(out["regimen_created_at"])
    out["regimen_first_use_date"] = pd.concat([first, out["regimen_id"].map(seen["first_seen"]), created], axis=1).min(axis=1).dt.normalize()
    stopped_last = pd.concat([last, out["regimen_id"].map(seen["last_seen"] + pd.Timedelta(days=1))], axis=1).max(axis=1).dt.normalize()
    # A stopped regimen with no delivered last date and no provider dose stops at the extraction date: it was stopped by then.
    stopped_last = stopped_last.fillna(pd.Timestamp(extraction_date).normalize())
    active = out["is_active"].astype("boolean").fillna(False).to_numpy(bool)
    # 2099-12-31 stands for "not stopped": the regimen was still in use at the extraction, and one fixed date avoids empty cells.
    out["regimen_last_use_date"] = stopped_last.where(~active, config.NO_STOP_DATE).astype("datetime64[ns]")
    return out


def check_use_dates(delivered_regimen: pd.DataFrame, current_regimen: pd.DataFrame, dose_history: pd.DataFrame) -> pd.DataFrame:
    """Would a newly delivered regimen table change the use dates? (for a corrected delivery from the provider)

    Input: the delivered table (as read from the parquet file, columns regimen_first_use_date / regimen_last_use_date or the delivered
    regimen_first_date / regimen_last_date, is_active, regimen_created_at, and the regimen id as IDPhacDo or regimen_id), the current cleaned regimen table and the dose
    table. Output: one row per regimen whose first or last use date would differ from the current one: regimen_id, current and new
    first and last use date. An empty table means no rebuild is needed for the dates. Example: a corrected first date earlier than the
    current one gives one row for that regimen.
    """
    new = delivered_regimen.rename(columns={"IDPhacDo": "regimen_id", "regimen_first_date": "regimen_first_use_date",
                                            "regimen_last_date": "regimen_last_use_date"})
    new = derive_use_dates(new.drop_duplicates("regimen_id")[["regimen_id", "is_active", "regimen_created_at", "regimen_first_use_date",
                                                              "regimen_last_use_date"]], dose_history)
    cur = current_regimen.drop_duplicates("regimen_id").set_index("regimen_id")[["regimen_first_use_date", "regimen_last_use_date"]]
    new = new.set_index("regimen_id").join(cur.add_suffix("_current"))
    differ = ~(new["regimen_first_use_date"].eq(new["regimen_first_use_date_current"]) | (new["regimen_first_use_date"].isna() & new["regimen_first_use_date_current"].isna())) \
        | ~(new["regimen_last_use_date"].eq(new["regimen_last_use_date_current"]) | (new["regimen_last_use_date"].isna() & new["regimen_last_use_date_current"].isna()))
    return new[differ].reset_index().rename(columns={"regimen_first_use_date": "new_first_use_date", "regimen_last_use_date": "new_last_use_date",
        "regimen_first_use_date_current": "current_first_use_date", "regimen_last_use_date_current": "current_last_use_date"})


def empty_interval_report(regimen: pd.DataFrame, flags: pd.DataFrame, dose_history: pd.DataFrame) -> pd.DataFrame:
    """One row per regimen dose with an empty interval before the last dose, for the provider to check.

    Columns: regimen_id, dose_no, disease_list, regimen_last_use_date, regimen_all_rows_empty (every row of the regimen
    has an empty interval), doses_given (given at the provider, any year) and doses_given_2023_2026.
    Example: regimen 185 (cholera) dose 2: 7,310 doses given, 222 of them in 2023 to 2026.
    """
    missing = flags[flags["is_interval_missing"]][["regimen_id", "dose_no"]]
    info = regimen[["regimen_id", "dose_no", "disease_list"] + (["regimen_last_use_date"] if "regimen_last_use_date" in regimen else [])]
    empty_by_regimen = regimen.groupby("regimen_id")["interval_days"].apply(lambda s: bool(s.isna().all()))
    given = dose_history[dose_history["source"].eq("internal") & dose_history["completed_on"].notna()]
    year = given["completed_on"].dt.year
    counts = given.assign(in_window=year.between(2023, 2026)).groupby(["regimen_id", "dose_no"]).agg(
        doses_given=("dose_id", "size"), doses_given_2023_2026=("in_window", "sum")).reset_index()
    out = missing.merge(info, on=["regimen_id", "dose_no"], how="left").merge(
        counts, on=["regimen_id", "dose_no"], how="left")
    out["regimen_all_rows_empty"] = out["regimen_id"].map(empty_by_regimen)
    out[["doses_given", "doses_given_2023_2026"]] = out[["doses_given", "doses_given_2023_2026"]].fillna(0).astype(int)
    return out.sort_values(["regimen_id", "dose_no"]).reset_index(drop=True)
