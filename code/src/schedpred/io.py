"""Loaders: read the files of the data provider (CSV / CSV.gz / Parquet, possibly split in parts), check the
columns against schema.py and cast to the schema dtypes.

- Missing required column -> ``SchemaError`` listing every missing column.
- Missing optional column -> warning, and the column is added empty so downstream code can
  rely on it being present.
- Columns not in the spec -> warning, kept as they are.
- Values that cannot be parsed to the spec type -> warning with a count (they become empty).

Files are found by code name or sheet name, e.g. ``dose_history.parquet``,
``B_2_LichSuTiem.csv.gz`` or ``B_2_LichSuTiem_part01.csv.gz``.

B_2 is delivered differently from the spec (data_spec "delivery notes of the data provider for B_2");
:func:`adapt_dose_history` maps it back using the center table and B_4 before validation.
Every mapping applied is listed in ``df.attrs["adapted"]``.

The two geography files (``geography_customer`` and ``geography_dose``, see geography.py) are not
tables of the data contract; :func:`load_geography` reads them from a folder on their own.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from schedpred import config, geography, schema

EXTENSIONS = (".parquet", ".csv.gz", ".csv")
_TRUE = {"true", "t", "1", "yes", "y"}
_FALSE = {"false", "f", "0", "no", "n"}


class SchemaError(ValueError):
    """A delivered table does not match the data contract."""


class DataWarning(UserWarning):
    """Non-fatal problem in a delivered table."""


def find_files(table: schema.Table, directory: Path) -> list[Path]:
    """All files in ``directory`` for ``table`` (several parts are allowed, one format only)."""
    directory = Path(directory)
    found: dict[str, list[Path]] = {}
    for path in sorted(directory.iterdir()) if directory.is_dir() else []:
        lower = path.name.lower()
        ext = next((e for e in EXTENSIONS if lower.endswith(e)), None)
        if ext is None:
            continue
        stem = lower[: -len(ext)]
        for prefix in (table.name.lower(), table.sheet.lower()):
            if stem == prefix or stem.startswith(prefix + "_") or stem.startswith(prefix + "-"):
                found.setdefault(ext, []).append(path)
                break
    if len(found) > 1:
        raise SchemaError(f"{table.name}: files in several formats in {directory}: {found}")
    return next(iter(found.values()), [])


def _read(path: Path) -> pd.DataFrame:
    if path.name.lower().endswith(".parquet"):
        return pd.read_parquet(path)
    # Read every column as text; casting is done by the schema, not by pandas guessing.
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8")


def _cast(s: pd.Series, col: schema.Column, table: str) -> pd.Series:
    t = col.spec_type
    if t == "STRING":
        out = s.astype("string").str.strip().replace("", pd.NA)
        return out
    if t in schema.DATE_TYPES:
        out = pd.to_datetime(s, errors="coerce")
        if getattr(out.dt, "tz", None) is not None:
            out = out.dt.tz_localize(None)
        if t == "DATE":
            out = out.dt.normalize()
        out = out.astype("datetime64[ns]")
    elif t == "BOOL":
        if pd.api.types.is_bool_dtype(s) or str(s.dtype) == "boolean":
            return s.astype("boolean")
        text = s.astype("string").str.strip().str.lower()
        out = pd.Series(pd.NA, index=s.index, dtype="boolean")
        out[text.isin(_TRUE).fillna(False)] = True
        out[text.isin(_FALSE).fillna(False)] = False
    else:  # INT, INT (0/1), FLOAT, NUMERIC
        num = pd.to_numeric(s, errors="coerce")
        if t in ("INT", "INT (0/1)"):
            frac = num.notna() & (np.floor(num) != num)
            num = num.mask(frac)
            if frac.any():
                warnings.warn(f"{table}.{col.name}: {int(frac.sum())} non-integer values set empty",
                              DataWarning, stacklevel=3)
            if t == "INT (0/1)":
                bad = num.notna() & ~num.isin([0, 1])
                if bad.any():
                    warnings.warn(f"{table}.{col.name}: {int(bad.sum())} values not 0/1 set empty",
                                  DataWarning, stacklevel=3)
                num = num.mask(bad)
        out = num.astype(col.dtype)
    lost = int((s.notna() & out.isna()).sum())
    if lost:
        warnings.warn(f"{table}.{col.name}: {lost} values could not be read as {t} and were set empty",
                      DataWarning, stacklevel=3)
    return out


def adapt_dose_history(
    raw: pd.DataFrame, center: pd.DataFrame | None = None, regimen: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Map B_2 as delivered by the data provider to the spec columns. Returns the frame and what was done."""
    df = raw.rename(columns=lambda c: str(c).strip()).copy()
    notes: list[str] = []
    for old, new in schema.DOSE_HISTORY_RENAMES.items():
        if old in df and new not in df:
            df = df.rename(columns={old: new})
            notes.append(f"{old} renamed to {new}")
    if "is_external" in df:
        if "source" not in df:
            flag = pd.to_numeric(df["is_external"], errors="coerce")
            df["source"] = flag.map({1: "external", 0: "internal"})
            notes.append("source derived from is_external")
        df = df.drop(columns=["is_external"])
    if "recorded_at" not in df and "schedule_created_at" in df:
        df["recorded_at"] = df["schedule_created_at"]
        notes.append("recorded_at = schedule_created_at")

    # Regions come from B_8 via the injection center (project rules 8l); external doses have
    # no injection center, so they fall back to the center of the regimen.
    center_cols = [c for c in ("internal_region", "center_province") if c not in df]
    if center_cols and center is not None and "center_id" in df:
        key = df["center_id"].astype("string")
        if "injection_center_id" in df:
            key = df["injection_center_id"].astype("string").fillna(key)
        ref = center[["center_id", *center_cols]].astype({"center_id": "string"})
        df = df.assign(_key=key).merge(
            ref.rename(columns={"center_id": "_key"}), on="_key", how="left").drop(columns="_key")
        notes.append(f"{', '.join(center_cols)} joined from B_8 via injection_center_id")

    rule_cols = {"max_age_days": "max_age_days", "min_age_days": "min_age_days",
                 "recommended_interval_days": "interval_days"}
    rule_cols = {k: v for k, v in rule_cols.items() if k not in df}
    if rule_cols and regimen is not None and {"regimen_id", "dose_no"} <= set(df.columns):
        ref = regimen[["regimen_id", "dose_no", *rule_cols.values()]].rename(
            columns={v: k for k, v in rule_cols.items()})
        keys = {c: pd.to_numeric(df[c], errors="coerce").astype("Int64") for c in ("regimen_id", "dose_no")}
        df = df.assign(_r=keys["regimen_id"], _d=keys["dose_no"]).merge(
            ref.rename(columns={"regimen_id": "_r", "dose_no": "_d"}).astype({"_r": "Int64", "_d": "Int64"}),
            on=["_r", "_d"], how="left").drop(columns=["_r", "_d"])
        notes.append(f"{', '.join(rule_cols)} joined from B_4 (regimen_id x dose_no)")
    return df, notes


def validate_and_cast(df: pd.DataFrame, table: schema.Table, allow_missing: tuple[str, ...] = ()) -> pd.DataFrame:
    """Check columns against the contract and return a copy with schema dtypes and order.

    ``allow_missing``: required columns that may be absent for now (warned, added empty).
    """
    df = df.rename(columns=lambda c: str(c).strip())
    deferred = [c for c in allow_missing if c in table.required and c not in df.columns]
    if deferred:
        warnings.warn(f"{table.name}: required column(s) not delivered yet, added empty: {deferred}",
                      DataWarning, stacklevel=2)
    missing_req = [c for c in table.required if c not in df.columns and c not in deferred]
    if missing_req:
        raise SchemaError(
            f"{table.name} ({table.sheet}): missing required column(s) {missing_req}. "
            "See data/schema/data_spec.md in the research project."
        )
    missing_opt = [c for c in table.optional if c not in df.columns]
    if missing_opt:
        warnings.warn(f"{table.name}: optional column(s) not delivered, added empty: {missing_opt}",
                      DataWarning, stacklevel=2)
    tolerated = schema.DOSE_HISTORY_TOLERATED if table is schema.DOSE_HISTORY else ()
    extra = [c for c in df.columns if c not in table.column_names]
    if [c for c in extra if c not in tolerated]:
        warnings.warn(f"{table.name}: column(s) not in the spec, kept as is: "
                      f"{[c for c in extra if c not in tolerated]}", DataWarning, stacklevel=2)

    out = pd.DataFrame(index=df.index)
    for col in table.columns:
        if col.name in df.columns:
            out[col.name] = _cast(df[col.name], col, table.name)
        else:
            out[col.name] = pd.Series(pd.NA, index=df.index).astype(col.dtype)
    for c in extra:
        out[c] = df[c]
    out.attrs["missing_optional"] = missing_opt
    out.attrs["deferred_required"] = deferred
    out.attrs["extra_columns"] = extra
    return out.reset_index(drop=True)


def load_table(
    name: str, directory: Path = config.RAW_DIR,
    center: pd.DataFrame | None = None, regimen: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load one table by code name (e.g. ``"dose_history"``) from ``directory``.

    ``dose_history`` needs the loaded ``center`` and ``regimen`` tables to fill the columns the
    data provider delivers in other tables; :func:`load_all` passes them.
    """
    table = schema.TABLES[name]
    files = find_files(table, directory)
    if not files:
        raise FileNotFoundError(f"no file for {name} ({table.sheet}) in {directory}")
    raw = pd.concat([_read(f) for f in files], ignore_index=True)
    notes: list[str] = []
    allow_missing: tuple[str, ...] = ()
    if table is schema.DOSE_HISTORY:
        raw, notes = adapt_dose_history(raw, center, regimen)
        allow_missing = ("status",)
    out = validate_and_cast(raw, table, allow_missing)
    out.attrs["files"] = [str(f) for f in files]
    out.attrs["adapted"] = notes
    return out


# Reference tables first: dose_history is completed from them.
LOAD_ORDER = ("regimen", "center") + tuple(n for n in schema.TABLES if n not in ("regimen", "center"))


def load_all(directory: Path = config.RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load every table. Core tables must exist; optional tables (callcenter_call) may be absent."""
    tables = {}
    for name in LOAD_ORDER:
        try:
            tables[name] = load_table(name, directory, tables.get("center"), tables.get("regimen"))
        except FileNotFoundError:
            if name in schema.CORE_TABLES:
                raise
            warnings.warn(f"optional table {name} not delivered", DataWarning, stacklevel=2)
    return tables


GEOGRAPHY_FILES = {
    "geography_customer": ("customer_id", geography.GEOGRAPHY_CUSTOMER_COLUMNS),
    "geography_dose": ("dose_id", geography.GEOGRAPHY_DOSE_COLUMNS),
}


def load_geography(directory: Path = config.PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Read ``geography_customer`` and ``geography_dose`` from ``directory``.

    Each file must have exactly the columns of geography.py and one row per key (customer_id or
    dose_id). Output: ``{"geography_customer": table, "geography_dose": table}``, all columns as text.
    Example: ``load_geography(config.SYNTHETIC_DIR)["geography_dose"]``.
    """
    directory = Path(directory)
    out = {}
    for name, (key, columns) in GEOGRAPHY_FILES.items():
        path = next((directory / f"{name}{e}" for e in EXTENSIONS if (directory / f"{name}{e}").exists()), None)
        if path is None:
            raise FileNotFoundError(f"no file for {name} in {directory}")
        df = _read(path)
        if list(df.columns) != list(columns):
            raise SchemaError(f"{name}: columns {list(df.columns)} differ from {list(columns)}")
        if df[key].duplicated().any():
            raise SchemaError(f"{name}: {key} is not unique")
        out[name] = df.astype("string")
    return out


# --- The delivery of 2026-11-29: delivered names -> briefing names (module preprocess) ---------------

# Delivered columns that are consumed to build briefing columns (not kept under their delivered name).
_CONSUMED = {"dose_history": ("is_external", "invoice_price", "package_price", "invoice_discount",
                              "package_discount", "expiry_date")}
# Briefing columns built from delivered columns by adapt_delivered.
_BUILT = {"dose_history": ("source", "list_price", "discount_amount", "package_discount_amount",
                           "days_to_expiry", "recorded_at")}


def adapt_delivered(raw: pd.DataFrame, table_name: str) -> tuple[pd.DataFrame, list[str]]:
    """Give a delivered table the briefing names and values.

    Input: the delivered table and its code name (customer, dose_history, regimen, center, weekly_doses).
    Output: the table with briefing names and the list of what was done. Nothing is dropped except the
    price and expiry columns that are turned into list_price, discount_amount, package_discount_amount
    and days_to_expiry. Example: ``adapt_delivered(raw_customer, "customer")`` renames dob to birth_date
    and turns gender male/female into sex M/F.
    """
    df = raw.copy()
    notes: list[str] = []
    if table_name == "dose_history":
        contract = df["patient_pay_source"].eq("package_contract")
        package_price = pd.to_numeric(df["package_price"], errors="coerce")
        package_discount = pd.to_numeric(df["package_discount"], errors="coerce")
        df["list_price"] = package_price.where(contract, df["invoice_price"])
        df["discount_amount"] = package_discount.where(contract, df["invoice_discount"])
        df["package_discount_amount"] = package_discount
        notes.append("list_price and discount_amount: package columns when price_source is package_contract, "
                     "else invoice columns; package_discount_amount = package_discount")
        df["source"] = df["is_external"].map({0: "internal", 1: "external"})
        notes.append("source from is_external (0 internal, 1 external)")
        expiry = pd.to_datetime(df["expiry_date"]).dt.tz_localize(None).dt.normalize()
        completed = pd.to_datetime(df["completed_on"]).dt.normalize()
        days = (expiry - completed).dt.days
        df["days_to_expiry"] = days.where(expiry.dt.year > 1900)
        notes.append("days_to_expiry = expiry date minus completed_on; empty when the expiry date is 1900-01-01")
        df["recorded_at"] = df["schedule_created_at"]
        notes.append("recorded_at = schedule_created_at (data_spec delivery notes)")
        df = df.drop(columns=list(_CONSUMED["dose_history"]))
    renames = {o: n for o, n in schema.DELIVERED_RENAMES[table_name].items() if o in df.columns}
    df = df.rename(columns=renames)
    notes += [f"{o} renamed to {n}" for o, n in renames.items()]
    if table_name == "customer":
        df["sex"] = df["sex"].astype("string").str.strip().str.lower().map(schema.SEX_VALUES)
        notes.append("sex: male and female become M and F")
    if table_name == "weekly_doses":
        df["customer_type"] = df["customer_type"].replace(schema.WEEKLY_CUSTOMER_TYPE_VALUES)
        notes.append("customer_type: le_only becomes single, hd_only becomes package")
    return df, notes


def mapping_report(raw: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """One row per delivered column and per missing briefing column, with what happens to it.

    Columns: delivered_name, briefing_name, status (same name, renamed, built, consumed, delivered only,
    missing). Example: for customer, dob -> birth_date (renamed); first_visit_date -> missing.
    """
    briefing = schema.CONTRACT_TABLES[table_name].column_names
    renames = schema.DELIVERED_RENAMES[table_name]
    rows = []
    for c in raw.columns:
        if c in renames:
            rows.append((c, renames[c], "renamed"))
        elif c in _CONSUMED.get(table_name, ()):
            rows.append((c, "", "consumed (builds price or date columns)"))
        elif c in briefing:
            rows.append((c, c, "same name"))
        else:
            rows.append((c, c, "delivered only (kept)"))
    delivered_targets = {r[1] for r in rows} | set(_BUILT.get(table_name, ()))
    for name in briefing:
        if name in _BUILT.get(table_name, ()):
            rows.append(("", name, "built from delivered columns"))
        elif name not in delivered_targets:
            rows.append(("", name, "missing"))
    return pd.DataFrame(rows, columns=["delivered_name", "briefing_name", "status"])
