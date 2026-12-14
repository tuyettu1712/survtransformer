"""Cleaning of the provider's delivery into the tables of part 2 of the data contract.

Reads the delivered files in ``raw_dir`` (never writes there), gives every table the briefing names and
values, fills missing prices, flags regimen intervals, computes first_visit_date, sets the overall weight,
reads the holiday calendar, and writes one Parquet file per table in ``out_dir``: customer, dose_history,
regimen, center, calendar_week and weekly_doses. Every step writes its row counts before and after to a
log file in ``out_dir``.

Everything that depends on a date takes it as a required argument (no defaults): the price cut-off date,
the forecast origin and the training window. The forecast origin and training window are recorded in the
log; the cleaning itself uses only the cut-off date, because it builds no feature.

Old files of the six tables are moved to the archive folder before a run writes new ones. Files of other
tasks in ``out_dir`` (geography_customer, geography_dose, province_reference.csv, check files) are never
touched. Run from the command line with scripts/preprocess_run.py.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from schedpred import config, io, preprocess_prices, preprocess_regimen, schema

CLEANED_TABLES = ("customer", "dose_history", "regimen", "center", "calendar_week", "weekly_doses")


@dataclass
class StepLog:
    """One row per cleaning step: step, table, rows before, rows after, note."""

    rows: list[dict] = field(default_factory=list)

    def add(self, step: str, table: str, rows_before: int | None, rows_after: int | None, note: str = "") -> None:
        """Record a step. Example: ``log.add("standardize", "customer", 500000, 500000, "dob renamed")``."""
        self.rows.append({"step": step, "table": table, "rows_before": rows_before, "rows_after": rows_after,
                          "note": note})
        print(f"[{table}] {step}: {rows_before} -> {rows_after} {note[:150]}", flush=True)

    def to_frame(self) -> pd.DataFrame:
        """The log as a table."""
        return pd.DataFrame(self.rows, columns=["step", "table", "rows_before", "rows_after", "note"])

    def write(self, path: Path) -> Path:
        """Write the log as a CSV file (contains counts only, no data rows)."""
        self.to_frame().to_csv(path, index=False)
        return path


def _to_schema(df: pd.DataFrame, table: schema.Table, log: StepLog, name: str) -> pd.DataFrame:
    """Check columns against the delivered-table schema and cast types; required columns that the delivery
    does not have are added empty and written in the log. Returns the table with schema dtypes."""
    missing_required = tuple(c for c in table.required if c not in df.columns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", io.DataWarning)
        out = io.validate_and_cast(df, table, allow_missing=missing_required)
    extra = out.attrs.get("extra_columns", [])
    log.add("cast to schema types", name, len(df), len(out),
            f"required columns added empty: {list(missing_required)}; optional added empty: "
            f"{out.attrs.get('missing_optional', [])}; delivered columns with no briefing name kept: {extra}")
    return out


def clear_unrepresentable_dates(df: pd.DataFrame, table: str, log: StepLog) -> pd.DataFrame:
    """Set to empty every date or timestamp with a year before 1700 or after 2200, and log how many.

    The pipeline stores dates with nanosecond precision, which holds only the years 1677 to 2262. The
    delivery has a few impossible years (for example 2308 or 2626 on doses given elsewhere). Nothing is
    guessed: the value becomes empty and the count is written in the log. Example: a completed_on of
    2308-05-14 becomes empty."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            year = out[c].dt.year
            bad = (year < 1700) | (year > 2200)
            if bad.any():
                out.loc[bad, c] = pd.NaT
                log.add("impossible dates set empty", table, len(out), len(out), f"{c}: {int(bad.sum())} values")
    return out


def _contract_order(df: pd.DataFrame, table: schema.Table) -> pd.DataFrame:
    """Contract columns first, in contract order, then the kept extra columns."""
    wanted = [c for c in table.column_names if c in df.columns]
    return df[wanted + [c for c in df.columns if c not in wanted]]


def _validate(df: pd.DataFrame, table: schema.Table, log: StepLog) -> None:
    """Log every difference to the contract table; extra columns are allowed. Does not stop the run."""
    problems = schema.validate_frame(df, table, allow_extra=True)
    log.add("check against the contract", table.name, len(df), len(df),
            "matches" if not problems else "differences: " + " | ".join(problems))


def find_delivered(raw_dir: Path, table_name: str) -> Path:
    """Path of the delivered Parquet file of a table, found by its prefix in config.DELIVERED_PREFIXES."""
    prefix = config.DELIVERED_PREFIXES[table_name]
    found = sorted(p for p in Path(raw_dir).glob("*.parquet") if p.name.startswith(prefix))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one delivered file starting with {prefix} in {raw_dir}, found {found}")
    return found[0]


def standardize_center(raw: pd.DataFrame, log: StepLog) -> pd.DataFrame:
    """Center table with briefing names and schema types. 292 rows in and out in the delivery of 2026-11-29."""
    df, notes = io.adapt_delivered(raw, "center")
    out = _to_schema(df, schema.CENTER, log, "center")
    out = _contract_order(out, schema.CONTRACT_CENTER)
    _validate(out, schema.CONTRACT_CENTER, log)
    return out


def standardize_regimen(raw: pd.DataFrame, log: StepLog) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Regimen table (duplicates removed) and the interval flag table.

    Returns (regimen of part 2, flags with is_last_dose, is_interval_missing, is_next_dose_same_day per regimen
    dose). Example: 1,294 rows in, 1,289 out (regimens 159 and 161 repeat their dose 1)."""
    df, notes = io.adapt_delivered(raw, "regimen")
    for new_name, old_name in config.DISEASE_NAME_ALIASES.items():  # one disease, one name in every table
        changed = df["disease_list"].astype("string").str.contains(new_name, regex=False, na=False)
        df["disease_list"] = df["disease_list"].astype("string").str.replace(new_name, old_name, regex=False)
        log.add("same disease name in the regimen and dose tables", "regimen", len(df), len(df), f"{int(changed.sum())} rows: {new_name} -> {old_name}")
    out = _to_schema(df, schema.REGIMEN, log, "regimen")
    out, n_capped = preprocess_regimen.cap_max_age(out)
    log.add("maximum age above 110 years means no limit", "regimen", len(out), len(out),
            f"{n_capped} rows set to {config.NO_MAX_AGE_DAYS} days")
    clean, flags, notes = preprocess_regimen.clean_regimen(out)
    log.add("remove duplicate regimen rows", "regimen", len(out), len(clean), "; ".join(notes))
    log.add("interval flags", "regimen", len(clean), len(clean),
            f"is_last_dose {int(flags.is_last_dose.sum())}; is_interval_missing {int(flags.is_interval_missing.sum())}; "
            f"is_next_dose_same_day {int(flags.is_next_dose_same_day.sum())}")
    clean = clean.merge(flags, on=["regimen_id", "dose_no"], how="left")
    clean = _contract_order(clean, schema.CONTRACT_REGIMEN)
    _validate(clean, schema.CONTRACT_REGIMEN, log)
    return clean, flags


def mark_missing_vaccine_id(dose_history: pd.DataFrame) -> pd.DataFrame:
    """Add vaccine_id_missing: true where vaccine_id is empty (clause 2.3). Nothing is filled.
    Example: a dose given without an invoice has no vaccine_id, so the flag is true."""
    out = dose_history.copy()
    out["vaccine_id_missing"] = out["vaccine_id"].isna().astype(bool)
    return out


def standardize_dose_history(raw: pd.DataFrame, regimen_flags: pd.DataFrame, cutoff_date: pd.Timestamp,
                             log: StepLog) -> pd.DataFrame:
    """Dose table with briefing names, filled prices and the flag columns of the contract.

    Input: the delivered dose table, the interval flag table from standardize_regimen, the price cut-off
    date (required). Output: dose_history of part 2. The only rows removed are the doses given before the birth date (drop_doses_before_birth, in run_all)."""
    raw = clear_unrepresentable_dates(raw, "dose_history", log)
    df, notes = io.adapt_delivered(raw, "dose_history")
    log.add("rename and build columns", "dose_history", len(raw), len(df), "; ".join(notes))
    out = _to_schema(df, schema.DOSE_HISTORY, log, "dose_history")
    out, n_capped = preprocess_regimen.cap_max_age(out)
    log.add("maximum age above 110 years means no limit", "dose_history", len(out), len(out),
            f"{n_capped} doses set to {config.NO_MAX_AGE_DAYS} days")
    before_empty = int((out["source"].eq("internal") & out["completed_on"].notna() & out["patient_pay"].isna()).sum())
    out = preprocess_prices.fill_missing_prices(out, cutoff_date)
    after_empty = int((out["source"].eq("internal") & out["completed_on"].notna() & out["patient_pay"].isna()).sum())
    summary = out[out["price_filled"]].groupby("price_fill_basis").size().to_dict()
    log.add("fill missing prices", "dose_history", len(df), len(out),
            f"doses given at the provider without a price: {before_empty} before, {after_empty} after; "
            f"filled by basis: {summary}")
    out = preprocess_regimen.attach_interval_flags(out, regimen_flags)
    log.add("interval flags", "dose_history", len(out), len(out),
            f"is_interval_missing {int(out.is_interval_missing.sum())}; is_next_dose_same_day {int(out.is_next_dose_same_day.sum())}")
    out = mark_missing_vaccine_id(out)
    given = out["source"].eq("internal") & out["completed_on"].notna()
    log.add("vaccine_id_missing flag", "dose_history", len(out), len(out),
            f"all doses {int(out.vaccine_id_missing.sum())}; given at the provider {int((out.vaccine_id_missing & given).sum())}")
    out = _contract_order(out, schema.CONTRACT_DOSE_HISTORY)
    _validate(out, schema.CONTRACT_DOSE_HISTORY, log)
    return out


def set_overall_weight(customer: pd.DataFrame, population_total: int, sample_total: int) -> pd.DataFrame:
    """Fill customer.sample_weight with population divided by sample (clause 2.4).
    Example: 7,189,879 / 500,000 = 14.38 on every row."""
    out = customer.copy()
    out["sample_weight"] = pd.Series(population_total / sample_total, index=out.index, dtype="Float64")
    return out


def attach_strata_weights(customer: pd.DataFrame, weights: pd.DataFrame | None, log: StepLog) -> pd.DataFrame:
    """The place kept for the weight table the provider will deliver (strata_id, population, sample, weight).

    With no table the customer table is returned unchanged and the log says it waits for the provider.
    With a table: its population must sum to config.POPULATION_TOTAL and its sample to config.SAMPLE_TOTAL;
    each customer then gets the weight of its strata_id."""
    if weights is None:
        log.add("strata weights", "customer", len(customer), len(customer), "waiting for the provider")
        return customer
    pop, sample = weights.iloc[:, 1].sum(), weights.iloc[:, 2].sum()
    if pop != config.POPULATION_TOTAL or sample != config.SAMPLE_TOTAL:
        raise ValueError(f"weight table totals {pop} and {sample} differ from "
                         f"{config.POPULATION_TOTAL} and {config.SAMPLE_TOTAL}")
    table = weights.set_axis(["strata_id", "population", "sample", "weight_strata"], axis=1)
    out = customer.merge(table[["strata_id", "weight_strata"]], on="strata_id", how="left")
    out["sample_weight"] = out.pop("weight_strata").astype("Float64")
    log.add("strata weights", "customer", len(customer), len(out), "weight per strata_id attached")
    return out


def drop_doses_before_birth(dose_history: pd.DataFrame, raw_customer: pd.DataFrame, log: StepLog) -> pd.DataFrame:
    """Remove the doses whose given date is before the customer's birth date (1,184 doses in the delivery of 2026-12-12: such a date is an entry error).

    Input: the dose table of part 2, the delivered customer table (customer_id, dob), the log. Output: the dose table without these doses;
    they are never given, so they carry no information about when a customer comes. Example: a dose given on 2019-03-01 to a customer born
    on 2019-03-20 is removed; a dose on the birth date stays.
    """
    birth = pd.to_datetime(raw_customer.drop_duplicates("customer_id").set_index("customer_id")["dob"], errors="coerce")
    born = pd.to_datetime(dose_history["customer_id"].map(birth))
    before = dose_history["completed_on"].notna() & (dose_history["completed_on"].dt.normalize() < born.dt.normalize())
    out = dose_history[~before].reset_index(drop=True)
    log.add("remove doses given before the birth date", "dose_history", len(dose_history), len(out), f"{int(before.sum())} doses removed")
    return out


def standardize_customer(raw: pd.DataFrame, dose_history: pd.DataFrame, log: StepLog) -> pd.DataFrame:
    """Customer table: briefing names, sex M or F, first_visit_date, overall weight.

    first_visit_date is the earliest date of a dose given at the provider, over the whole history (the
    briefing's formula); empty for a customer with no such dose. 500,000 rows in and out."""
    raw = clear_unrepresentable_dates(raw, "customer", log)
    df, notes = io.adapt_delivered(raw, "customer")
    out = _to_schema(df, schema.CUSTOMER, log, "customer")
    provider = dose_history[dose_history["source"].eq("internal") & dose_history["completed_on"].notna()]
    first = provider.groupby("customer_id")["completed_on"].min()
    out["first_visit_date"] = out["customer_id"].map(first).astype("datetime64[ns]")
    log.add("first_visit_date", "customer", len(out), len(out),
            f"computed for {int(out.first_visit_date.notna().sum())} customers; empty for {int(out.first_visit_date.isna().sum())}")
    out = set_overall_weight(out, config.POPULATION_TOTAL, config.SAMPLE_TOTAL)
    log.add("overall weight", "customer", len(out), len(out), f"{config.OVERALL_WEIGHT:.4f} on every row")
    out = _contract_order(out, schema.CONTRACT_CUSTOMER)
    _validate(out, schema.CONTRACT_CUSTOMER, log)
    return out


def standardize_weekly_doses(raw: pd.DataFrame, log: StepLog) -> pd.DataFrame:
    """Weekly doses with briefing names; le_only and hd_only become single and package in customer_type."""
    raw = clear_unrepresentable_dates(raw, "weekly_doses", log)
    df, notes = io.adapt_delivered(raw, "weekly_doses")
    out = _to_schema(df, schema.WEEKLY_DOSES, log, "weekly_doses")
    out = _contract_order(out, schema.CONTRACT_WEEKLY_DOSES)
    _validate(out, schema.CONTRACT_WEEKLY_DOSES, log)
    return out


def build_calendar_week(path: Path, log: StepLog) -> pd.DataFrame:
    """Calendar table from the sheet of the holiday workbook (579 weeks, 2017-01-02 to 2028-01-31)."""
    raw = pd.read_excel(path, sheet_name=config.HOLIDAY_SHEET)
    out = _to_schema(raw, schema.CALENDAR_WEEK, log, "calendar_week")
    out = _contract_order(out, schema.CONTRACT_CALENDAR_WEEK)
    log.add("read holiday sheet", "calendar_week", len(raw), len(out),
            f"{out.week_start.min().date()} to {out.week_start.max().date()}")
    _validate(out, schema.CONTRACT_CALENDAR_WEEK, log)
    return out


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path, archive_dir: Path, stamp: str) -> list[Path]:
    """Move the existing files of the six tables from out_dir to archive_dir/<stamp>, then write the new ones.

    Only <table>.parquet for the six cleaned tables is moved; every other file in out_dir stays. Returns the
    paths written. Example: data/processed/customer.parquet."""
    out_dir, archive_dir = Path(out_dir), Path(archive_dir) / f"processed_{stamp}"
    for name in CLEANED_TABLES:
        old = out_dir / f"{name}.parquet"
        if old.exists():
            archive_dir.mkdir(parents=True, exist_ok=True)
            old.rename(archive_dir / old.name)
    written = []
    for name, df in tables.items():
        path = out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        written.append(path)
    return written


def run_all(raw_dir: Path, out_dir: Path, archive_dir: Path, cutoff_date: pd.Timestamp, origin: pd.Timestamp,
            train_start: pd.Timestamp, train_end: pd.Timestamp) -> StepLog:
    """Run every cleaning step on the delivery in raw_dir and write part 2 to out_dir.

    All dates are required: ``cutoff_date`` limits the price evidence, ``origin``, ``train_start`` and
    ``train_end`` are recorded in the log. Output: the StepLog (also written as a CSV in out_dir, with the
    list of regimen doses that have an empty interval). Example: run_all(raw, processed, archive,
    pd.Timestamp("2026-10-31"), pd.Timestamp("2025-10-31"), pd.Timestamp("2023-11-01"), pd.Timestamp("2025-10-31")).
    """
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = StepLog()
    log.add("run settings", "all", None, None,
            f"cutoff_date {pd.Timestamp(cutoff_date).date()}; origin {pd.Timestamp(origin).date()}; training window "
            f"{pd.Timestamp(train_start).date()} to {pd.Timestamp(train_end).date()}")
    tables: dict[str, pd.DataFrame] = {}
    tables["center"] = standardize_center(pd.read_parquet(find_delivered(raw_dir, "center")), log)
    tables["regimen"], flags = standardize_regimen(pd.read_parquet(find_delivered(raw_dir, "regimen")), log)
    tables["dose_history"] = standardize_dose_history(
        pd.read_parquet(find_delivered(raw_dir, "dose_history")), flags, cutoff_date, log)
    raw_customer = pd.read_parquet(find_delivered(raw_dir, "customer"))
    tables["dose_history"] = drop_doses_before_birth(tables["dose_history"], raw_customer, log)
    before = tables["regimen"][["regimen_id", "regimen_first_use_date", "regimen_last_use_date"]].drop_duplicates("regimen_id").set_index("regimen_id")
    tables["regimen"] = preprocess_regimen.derive_use_dates(tables["regimen"], tables["dose_history"])
    after = tables["regimen"][["regimen_id", "regimen_first_use_date", "regimen_last_use_date"]].drop_duplicates("regimen_id").set_index("regimen_id")
    log.add("first and last use dates of the regimens", "regimen", len(tables["regimen"]), len(tables["regimen"]),
            f"earlier first date than delivered: {int((after.regimen_first_use_date < before.regimen_first_use_date).sum())} regimens; later last date: "
            f"{int((after.regimen_last_use_date > before.regimen_last_use_date).sum())} regimens (provider doses among all customers); "
            f"still in use (last use {config.NO_STOP_DATE.date()}): {int(after.regimen_last_use_date.eq(config.NO_STOP_DATE).sum())} regimens")
    tables["customer"] = standardize_customer(raw_customer, tables["dose_history"], log)
    tables["customer"] = attach_strata_weights(tables["customer"], None, log)
    tables["weekly_doses"] = standardize_weekly_doses(pd.read_parquet(find_delivered(raw_dir, "weekly_doses")), log)
    tables["calendar_week"] = build_calendar_week(raw_dir / config.HOLIDAY_WORKBOOK, log)
    empty = preprocess_regimen.empty_interval_report(tables["regimen"], flags, tables["dose_history"])
    empty_path = out_dir / f"regimen_empty_intervals_{stamp}.csv"
    empty.to_csv(empty_path, index=False)
    log.add("list of empty intervals", "regimen", len(tables["regimen"]), len(empty),
            f"{empty.regimen_id.nunique()} regimens; written to {empty_path.name}")
    write_tables({k: tables[k] for k in CLEANED_TABLES}, out_dir, archive_dir, stamp)
    log.add("write tables", "all", None, None, "; ".join(f"{k} {len(v)}" for k, v in tables.items()))
    log.write(out_dir / f"preprocess_log_{stamp}.csv")
    return log
