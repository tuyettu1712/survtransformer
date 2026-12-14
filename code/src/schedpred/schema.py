"""Column contract for every table, encoded from data/schema/data_spec.md.

``required`` = the column must exist in the delivered file ("Bắt buộc"). It says nothing
about values: a required column may still be empty where the spec allows it (e.g.
``vaccine_id`` before the dose is given). ``nullable=False`` marks the few key columns
that must never be empty; the quality report flags nulls there.

``spec_type`` is the type exactly as written in data_spec.md; ``PANDAS_DTYPES`` maps it
to the pandas dtype used by the loaders. tests/test_schema.py checks this file against
data_spec.md, so update both together.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from schedpred import config

PANDAS_DTYPES = {
    "STRING": "string",
    "INT": "Int64",
    "INT (0/1)": "Int8",
    "FLOAT": "Float64",
    "NUMERIC": "Float64",
    "BOOL": "boolean",
    "DATE": "datetime64[ns]",
    "TIMESTAMP": "datetime64[ns]",
    "LIST_INT": "object",  # each cell is a list of integers (contract part 3, visits.vaccine_ids)
    "LIST_STRING": "object",  # each cell is a list of strings (visits.diseases)
}
DATE_TYPES = ("DATE", "TIMESTAMP")


@dataclass(frozen=True)
class Column:
    name: str
    spec_type: str
    required: bool
    nullable: bool = True
    allowed: tuple = ()  # the only values the column may hold (empty tuple: no restriction); data contract part 2 and 3
    minimum: float | None = None  # smallest allowed value (numeric columns), None = no limit
    maximum: float | None = None

    @property
    def dtype(self) -> str:
        return PANDAS_DTYPES[self.spec_type]


@dataclass(frozen=True)
class Table:
    name: str  # code name, e.g. "customer"
    sheet: str  # sheet / file name of the data provider, e.g. "B_1_KhachHang"
    columns: tuple[Column, ...]
    key: tuple[str, ...] = ()  # columns that identify a row (checked for duplicates)
    part: int = 0  # part of the data contract: 2 = cleaned table, 3 = shared model input, 0 = not a contract table

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    @property
    def required(self) -> list[str]:
        return [c.name for c in self.columns if c.required]

    @property
    def optional(self) -> list[str]:
        return [c.name for c in self.columns if not c.required]

    def __getitem__(self, name: str) -> Column:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(f"{self.name} has no column {name!r}")


def _req(name: str, spec_type: str, nullable: bool = True) -> Column:
    return Column(name, spec_type, required=True, nullable=nullable)


def _opt(name: str, spec_type: str) -> Column:
    return Column(name, spec_type, required=False)


CUSTOMER = Table(
    name="customer",
    sheet="B_1_KhachHang",
    key=("customer_id",),
    columns=(
        _req("customer_id", "STRING", nullable=False),
        _req("birth_date", "DATE", nullable=False),
        _req("sex", "STRING"),
        _req("province_name", "STRING"),
        _req("first_visit_date", "DATE"),
        _req("first_package_date", "DATE"),  # empty if never bought a package
        _req("first_single_date", "DATE"),  # empty if never had a single dose
        _req("household_id", "STRING", nullable=False),
        _opt("household_size", "INT"),
        _req("strata_id", "STRING", nullable=False),
        _req("sample_weight", "FLOAT", nullable=False),
        _opt("profile_created_at", "TIMESTAMP"),
        _opt("created_via_web", "BOOL"),
        _opt("nationality", "STRING"),
        _opt("occupation_code", "INT"),
        _opt("is_anonymous", "BOOL"),
        _opt("is_expected_birth", "BOOL"),
        _opt("pregnancy_weeks", "INT"),
        _opt("gestational_age_at_birth", "INT"),
    ),
)

DOSE_HISTORY = Table(
    name="dose_history",
    sheet="B_2_LichSuTiem",
    key=("dose_id",),
    columns=(
        _req("dose_id", "STRING", nullable=False),
        _req("customer_id", "STRING", nullable=False),
        _req("regimen_id", "INT", nullable=False),
        _req("dose_no", "INT", nullable=False),
        _opt("recommended_interval_days", "INT"),  # = B_4 interval_days; may be left out of B_2
        _req("vaccine_id", "INT"),  # every row: not given yet -> product of the regimen
        _req("vaccine_name", "STRING"),
        _req("disease_list", "STRING"),  # every row: no invoice -> diseases of the regimen
        _opt("expected_date", "DATE"),  # overwritten: NEVER a feature or label
        _req("schedule_created_at", "TIMESTAMP", nullable=False),
        _opt("schedule_updated_at", "TIMESTAMP"),  # not for modelling
        _req("completed_on", "DATE"),  # empty if not given yet
        _req("source", "STRING", nullable=False),  # delivered as is_external 0/1
        _req("recorded_at", "TIMESTAMP", nullable=False),  # = schedule_created_at, not delivered
        _req("status", "STRING", nullable=False),  # data checks only
        _opt("status_updated_at", "TIMESTAMP"),  # not for modelling
        _req("center_id", "STRING"),  # delivered as dose_center_id: center where the regimen was created (8l)
        _req("injection_center_id", "STRING"),  # where the dose was given; empty for external doses. Regions use it
        _req("internal_region", "STRING"),  # from B_8 via injection_center_id
        _req("payment_type", "STRING"),  # from the dose row (IsGoi / HopDongID); empty for external doses
        _req("package_id", "STRING"),  # empty for single doses
        _req("list_price", "NUMERIC"),
        _req("discount_amount", "NUMERIC"),
        _req("patient_pay", "NUMERIC"),
        _req("price_source", "STRING", nullable=False),  # contract / invoice_session / invoice_date / none
        _req("max_age_days", "INT"),  # may be left out of B_2: filled from B_4; above 110 years stored as 54,750 days (no limit)
        _opt("min_age_days", "INT"),
        _opt("is_booster", "INT (0/1)"),
        _req("patient_regimen_id", "STRING", nullable=False),
        _opt("center_province", "STRING"),
        _opt("package_planned_date", "DATE"),  # treated like expected_date: not a feature
        _req("package_discount_pct", "FLOAT"),
        _opt("package_discount_amount", "NUMERIC"),
        _opt("qty", "NUMERIC"),
        _opt("unit_id", "INT"),
        _opt("sms_sent_at", "TIMESTAMP"),
        _opt("prescribed_date", "DATE"),
        _opt("doctor_id", "STRING"),
        _opt("counter_id", "INT"),
        _opt("payment_method", "STRING"),
        _opt("is_after_hours", "BOOL"),
        _opt("room_id", "INT"),
        _opt("is_mobile_room", "BOOL"),
        _opt("is_reserved", "BOOL"),
        _opt("days_to_expiry", "INT"),
    ),
)

CALENDAR_WEEK = Table(
    name="calendar_week",
    sheet="B_3_LichTuan_NgayLe",
    key=("week_start",),
    columns=(
        _req("week_start", "DATE", nullable=False),
        _req("iso_year", "INT", nullable=False),
        _req("iso_week", "INT", nullable=False),
        _req("month", "INT", nullable=False),
        _req("tet_date", "DATE", nullable=False),
        _req("weeks_to_tet", "INT", nullable=False),
        _req("tet_days_in_week", "INT", nullable=False),
        _req("holiday_days_in_week", "INT", nullable=False),
        _opt("holiday_names", "STRING"),
    ),
)

REGIMEN = Table(
    name="regimen",
    sheet="B_4_PhacDo",
    key=("regimen_id", "dose_no"),
    columns=(
        _req("regimen_id", "INT", nullable=False),
        _req("dose_no", "INT", nullable=False),
        _req("n_doses", "INT", nullable=False),
        _req("product_id", "INT"),
        _req("disease_list", "STRING"),
        _req("interval_days", "INT"),  # days from this dose to the next one; empty on the last dose
        _opt("interval_type", "INT"),
        _req("min_age_days", "INT"),
        _req("max_age_days", "INT"),  # above 110 years in the delivery means no limit: stored as 54,750 days (150 years)
        _opt("regimen_created_at", "TIMESTAMP"),
        _opt("regimen_first_use_date", "DATE"),  # earliest of the delivered first date, the first provider dose and the Vietnam day of regimen_created_at
        _opt("regimen_last_use_date", "DATE"),  # the day it has stopped from (2099-12-31 when still in use); in use on day d when first <= d < last
        _opt("launch_date", "DATE"),  # the launch plan (preprocess_inputs.regimen_catalog); with product_id filled from the whole dose history
    ),
)

CENTER = Table(
    name="center",
    sheet="B_8_TrungTam",
    key=("center_id",),
    columns=(
        _req("center_id", "STRING", nullable=False),
        _req("center_province", "STRING"),
        _req("internal_region", "STRING"),
        _opt("opened_date", "DATE"),
        _opt("closed_date", "DATE"),  # empty while the center is open
    ),
)

CALLCENTER_CALL = Table(
    name="callcenter_call",
    sheet="B_5_CuocGoiTongDai",
    columns=(
        _opt("customer_id", "STRING"),
        _opt("dose_id", "STRING"),
        _opt("call_datetime", "TIMESTAMP"),
        _opt("call_outcome", "STRING"),
        _opt("new_appointment_date", "DATE"),
    ),
)

SAMPLE_ALLOCATION = Table(
    name="sample_allocation",
    sheet="B_6_PhanBoMau",
    key=("strata_id",),
    columns=(
        _req("strata_id", "STRING", nullable=False),
        _req("cohort", "STRING", nullable=False),
        _req("age_bin", "STRING", nullable=False),
        _req("internal_region", "STRING", nullable=False),
        _req("customer_type", "STRING", nullable=False),
        _req("N_h", "INT", nullable=False),
        _req("pct_population", "FLOAT"),
        _req("n_h", "INT", nullable=False),
        _req("pct_sample", "FLOAT"),
        _req("weight", "FLOAT", nullable=False),
    ),
)

WEEKLY_DOSES = Table(
    name="weekly_doses",
    sheet="B_7_SoMuiTheoTuan",
    # One row per combination of week_start .. is_regimen_start (data_spec B_7).
    key=(
        "week_start", "vaccine_id", "disease_list", "internal_region",
        "age_bin", "customer_type", "first_visit_week", "had_appointment", "is_regimen_start",
    ),
    columns=(
        _req("week_start", "DATE", nullable=False),
        _req("vaccine_id", "INT", nullable=False),
        _req("disease_list", "STRING"),
        _req("internal_region", "STRING"),
        _req("age_bin", "STRING"),
        _req("customer_type", "STRING"),
        _req("first_visit_week", "DATE"),
        _req("had_appointment", "INT (0/1)"),
        _opt("is_regimen_start", "INT (0/1)"),
        _req("doses", "INT", nullable=False),
        _req("doses_discounted", "INT"),
        _req("discount_total", "NUMERIC"),
        _req("list_price_total", "NUMERIC"),
        _opt("customers", "INT"),
        _opt("visits", "INT"),
    ),
)

TABLES: dict[str, Table] = {
    t.name: t
    for t in (CUSTOMER, DOSE_HISTORY, CALENDAR_WEEK, REGIMEN, CENTER, CALLCENTER_CALL, SAMPLE_ALLOCATION,
              WEEKLY_DOSES)
}
# Tables that are not (yet) a section of data_spec.md.
NOT_IN_SPEC: tuple[str, ...] = ()

# Tables the pipeline cannot run without. callcenter_call is a stretch table (may never arrive).
CORE_TABLES = ("customer", "dose_history", "calendar_week", "regimen", "center", "sample_allocation", "weekly_doses")

# Fields that change without their own date (project rules 8b). Never used for features,
# labels or the state at the origin; only for data checks.
UNDATED_MUTABLE_FIELDS = (
    "expected_date", "status", "status_updated_at", "schedule_updated_at", "package_planned_date",
)

# --- How the data provider actually delivers B_2 (data_spec "delivery notes of the data provider for B_2") ---
# The loader maps the delivered file back to the columns above; see io.adapt_dose_history.
DOSE_HISTORY_RENAMES = {"dose_center_id": "center_id"}
# Required in the spec but delivered differently or later; missing -> filled / warned, not an error.
DOSE_HISTORY_DERIVED = {
    "source": "from is_external (1 = external, 0 = internal)",
    "recorded_at": "= schedule_created_at (same source column)",
    "internal_region": "from B_8 via injection_center_id (dose_center_id if empty)",
    "max_age_days": "from B_4 (regimen_id x dose_no)",
    "status": "not delivered yet by the data provider; only used for data checks",
}
# Columns we accept without a warning if they ever appear (project rules 8d).
DOSE_HISTORY_TOLERATED = ("is_external", "min_interval_days", "max_interval_days", "geography_region")


# =============================================================================================
# The data contract (docs/data_contract.md, parts 2 and 3 and Appendix A)
# =============================================================================================
# Part 2 = the cleaned tables written by the cleaning (preprocess.py) to data/processed/<table>.parquet.
# Part 3 = the shared model inputs built by preprocess_inputs.py from part 2.
# The tables above (TABLES) describe the files as the provider delivers them and are checked
# against data_spec.md. The tables below describe the contract: the part 2 tables start from the
# same columns and add the flag columns of clause 2.3; the part 3 tables are new. Appendix A of the
# contract is checked against these objects by tests/test_schema.py.


class ContractError(ValueError):
    """A frame does not match a table of the data contract."""


def _restrict(table: Table, part: int, flags: tuple[Column, ...] = (), **limits: dict) -> Table:
    """Copy of ``table`` for the contract: set the part, add flag columns, add allowed values or limits.

    ``limits`` maps a column name to a dict with any of ``allowed``, ``minimum``, ``maximum``.
    Example: ``_restrict(CUSTOMER, 2, sex={"allowed": ("M", "F")})``.
    """
    cols = []
    for c in table.columns:
        extra = limits.pop(c.name, None)
        cols.append(replace(c, **extra) if extra else c)
    assert not limits, f"unknown columns for {table.name}: {sorted(limits)}"
    return replace(table, columns=tuple(cols) + tuple(flags), part=part)


def _col(name: str, spec_type: str, nullable: bool = False, **limits) -> Column:
    """A required column of a contract table; ``nullable`` says whether it may hold empty values."""
    return Column(name, spec_type, required=True, nullable=nullable, **limits)


# --- Part 2 ------------------------------------------------------------------------------------
# Clause 2.3 and Appendix A.3: the flag columns added by the cleaning. Appendix A lists four of them
# (price_filled, price_fill_basis, vaccine_id_missing, is_interval_missing). price_fill_n and
# is_next_dose_same_day are added on top: they record how a price was filled and an interval of 0 before the last
# dose; the contract file does not list them yet.
EXTRA_BEYOND_APPENDIX = {"dose_history": ("price_fill_n", "is_next_dose_same_day"),
                         "candidates": ("is_interval_missing", "product_id"),
                         "spells": ("days_before_training_start",), "regimen": ("is_last_dose", "is_interval_missing", "is_next_dose_same_day", "launch_date", "regimen_first_use_date",
                                     "regimen_last_use_date")}
CONTRACT_CUSTOMER = _restrict(CUSTOMER, 2, sex={"allowed": config.SEXES})
CONTRACT_DOSE_HISTORY = _restrict(
    DOSE_HISTORY, 2,
    flags=(_col("price_filled", "BOOL"), _col("price_fill_basis", "STRING", nullable=True),
           _col("vaccine_id_missing", "BOOL"), _col("is_interval_missing", "BOOL"),
           _col("price_fill_n", "INT", nullable=True, minimum=1), _col("is_next_dose_same_day", "BOOL")),
    source={"allowed": config.SOURCES}, status={"allowed": config.DOSE_STATUSES},
    payment_type={"allowed": config.PAYMENT_TYPES},
    # Appendix A.3 lists four values; the delivery has only invoice and package_contract (cannot be told apart further).
    price_source={"allowed": config.PRICE_SOURCES + ("invoice", "package_contract")},
)
# The regimen table also carries the interval flags (the numeric candidate update reads them; Appendix A.4 does not list them).
CONTRACT_REGIMEN = _restrict(REGIMEN, 2, interval_type={"allowed": (1, 2, 3)},
                             flags=(_col("is_last_dose", "BOOL"), _col("is_interval_missing", "BOOL"),
                                    _col("is_next_dose_same_day", "BOOL")))
CONTRACT_CENTER = _restrict(CENTER, 2)
CONTRACT_CALENDAR_WEEK = _restrict(CALENDAR_WEEK, 2, tet_days_in_week={"minimum": 0, "maximum": 7},
                                   holiday_days_in_week={"minimum": 0, "maximum": 7})
CONTRACT_WEEKLY_DOSES = _restrict(
    WEEKLY_DOSES, 2, age_bin={"allowed": config.AGE_BIN_LABELS},
    customer_type={"allowed": ("package", "single", "hybrid")}, had_appointment={"allowed": (0, 1)},
    is_regimen_start={"allowed": (0, 1)},
)

# --- Part 3 (clauses 3.1 to 3.4, Appendix A.8 to A.11) ------------------------------------------
VACCINE_DISEASE = Table(
    name="vaccine_disease", sheet="contract_3_1", part=3, key=("vaccine_id", "disease"),
    columns=(_col("vaccine_id", "INT"), _col("disease", "STRING"), _col("n_doses", "INT", minimum=1)),
)
VISITS = Table(
    name="visits", sheet="contract_3_2", part=3, key=("customer_id", "visit_date"),
    columns=(
        _col("customer_id", "STRING"), _col("visit_date", "DATE"), _col("visit_index", "INT", minimum=1),
        _col("source", "STRING", allowed=("provider", "external")),
        _col("vaccine_ids", "LIST_INT"), _col("diseases", "LIST_STRING"),
        _col("n_doses", "INT", minimum=1),
        _col("days_since_previous_visit", "INT", nullable=True, minimum=0),  # empty on the first visit of a customer
        _col("entered_in_system_date", "DATE"),  # the day the visit is in the system (visit date, or entry date of an outside dose)
        _col("is_entered_before_origin", "BOOL"),
    ),
)
SPELLS = Table(
    name="spells", sheet="contract_3_3", part=3,
    # Appendix A.10 names spell_id as the key; clause 3.3 says a spell that crosses the origin becomes
    # two rows (train and test), so the key also holds split in case both rows keep the same spell_id.
    key=("spell_id", "split"),
    columns=(
        _col("customer_id", "STRING"), _col("spell_id", "STRING"), _col("start_date", "DATE"),
        _col("end_date", "DATE"), _col("duration_days", "INT", minimum=1, maximum=731),
        _col("event", "INT (0/1)", allowed=(0, 1)), _col("split", "STRING", allowed=("train", "test")),
        _col("days_waited_at_origin", "INT", nullable=True, minimum=0),  # test rows only
        # days_before_training_start = 2023-11-01 minus start_date in days, 0 if the spell starts later (not in Appendix A)
        _col("days_before_training_start", "INT", minimum=0),
        _col("sample_weight", "FLOAT", minimum=0),
    ),
)
CANDIDATES = Table(
    name="candidates", sheet="contract_3_4", part=3, key=("spell_id", "disease"),  # one candidate per spell and disease
    columns=(
        _col("spell_id", "STRING"), _col("candidate_id", "STRING"), _col("disease", "STRING"),
        _col("regimen_id", "INT"), _col("dose_no", "INT", minimum=1),
        _col("product_id", "INT", nullable=True),  # product of the reference dose (empty when no dose of the regimen was given)
        _col("candidate_kind", "STRING", allowed=("series_in_progress", "new_disease", "no_series_open")),
        _col("has_open_planned_dose", "INT (0/1)", allowed=(0, 1)),
        _col("open_planned_dose_age_days", "INT", nullable=True, minimum=0),  # days since the earliest open schedule row of the disease was created (empty if none; expected_date and package_planned_date are never read)
        _col("due_date", "DATE", nullable=True),
        _col("days_until_due_date", "INT", nullable=True),  # empty when the interval is unknown: never invented
        _col("is_given_at_next_visit", "INT (0/1)", nullable=True, allowed=(0, 1)),  # training rows only
        _col("is_interval_missing", "BOOL"),  # the regimen interval before this dose is unknown, so no due date
        _col("reference_dose_id", "STRING"),  # the dose that describes the candidate (course and dose number, or customer and regimen)
        _col("is_completed_regimen", "BOOL"),  # the customer completed a regimen of this disease
        _col("n_doses_received", "INT", minimum=0),  # doses of this disease received before the date
        _col("days_since_last_dose", "INT", nullable=True, minimum=0),  # empty if none
        _col("is_within_launched_age_range", "BOOL"),  # inside the age range of a launched regimen of this disease today
        _col("is_older_than_every_max_age", "BOOL"),  # older than the maximum age of every launched regimen (max_age_days as they are)
        _col("has_waiting_time_regimen", "BOOL"),  # a regimen of this disease has a waiting time after its last dose
        _col("waiting_time_end_date", "DATE", nullable=True),  # last dose + that waiting time (for example Td: 10 years)
    ),
)

PART2_TABLES: dict[str, Table] = {t.name: t for t in (
    CONTRACT_CUSTOMER, CONTRACT_DOSE_HISTORY, CONTRACT_REGIMEN, CONTRACT_CENTER, CONTRACT_CALENDAR_WEEK,
    CONTRACT_WEEKLY_DOSES)}
PART3_TABLES: dict[str, Table] = {t.name: t for t in (VACCINE_DISEASE, VISITS, SPELLS, CANDIDATES)}
CONTRACT_TABLES: dict[str, Table] = {**PART2_TABLES, **PART3_TABLES}
# Not contract tables, kept in TABLES for the loaders: sample_allocation (waits for the provider; the
# contract leaves open whether it becomes a part 2 output) and callcenter_call (a stretch table).
# The three prediction files of part 5 (next_visit, dose_probs, chain_samples) are not encoded here.


def validate_frame(df: pd.DataFrame, table: Table, allow_extra: bool = False) -> list[str]:
    """List every way ``df`` fails to match the contract table ``table``; an empty list means it matches.

    Checks: missing columns, columns not in the contract, type of each column, empty values in columns
    that may not be empty, allowed values, minimum and maximum, duplicate keys. Pure: reads only ``df``.
    ``allow_extra`` accepts columns that are not in the contract (columns the provider delivered that
    have no briefing name are kept in the cleaned tables).
    Example: ``validate_frame(spells, schema.SPELLS)`` returns
    ``["spells.event: value 2 not allowed (allowed [0, 1])"]`` when one event is 2.
    """
    problems: list[str] = []
    names = table.column_names
    missing = [c for c in names if c not in df.columns]
    if missing:
        problems.append(f"{table.name}: missing columns {missing}")
    extra = [c for c in df.columns if c not in names]
    if extra and not allow_extra:
        problems.append(f"{table.name}: columns not in the contract {extra}")
    for col in table.columns:
        if col.name not in df.columns:
            continue
        s = df[col.name]
        where = f"{table.name}.{col.name}"
        bad_type = _type_problem(s, col)
        if bad_type:
            problems.append(f"{where}: {bad_type}")
            continue
        if not col.nullable and s.isna().any():
            problems.append(f"{where}: {int(s.isna().sum())} empty values but the column may not be empty")
        values = s.dropna()
        if col.allowed and not values.empty:
            outside = values[~values.isin(col.allowed)]
            if not outside.empty:
                problems.append(f"{where}: value {outside.iloc[0]!r} not allowed (allowed {list(col.allowed)})")
        if (col.minimum is not None or col.maximum is not None) and not values.empty:
            if col.minimum is not None and values.min() < col.minimum:
                problems.append(f"{where}: value {values.min()} below the minimum {col.minimum}")
            if col.maximum is not None and values.max() > col.maximum:
                problems.append(f"{where}: value {values.max()} above the maximum {col.maximum}")
    key = list(table.key)
    if key and all(c in df.columns for c in key) and df.duplicated(subset=key).any():
        problems.append(f"{table.name}: {int(df.duplicated(subset=key).sum())} duplicate rows for the key {key}")
    return problems


def check_frame(df: pd.DataFrame, table: Table, allow_extra: bool = False) -> None:
    """Raise ``ContractError`` listing every problem of ``validate_frame``; do nothing when there is none."""
    problems = validate_frame(df, table, allow_extra)
    if problems:
        raise ContractError("; ".join(problems))


def _type_problem(s: pd.Series, col: Column) -> str:
    """Why the dtype or the values of ``s`` do not fit ``col.spec_type``; empty string when they fit."""
    t = col.spec_type
    values = s.dropna()
    if t == "STRING":
        if not (pd.api.types.is_string_dtype(s) or s.dtype == object):
            return f"expected text, got {s.dtype}"
        if s.dtype == object and not all(isinstance(v, str) for v in values.head(1000)):
            return f"expected text, got {s.dtype} with other values"
    elif t in ("INT", "INT (0/1)"):
        if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            return f"expected whole numbers, got {s.dtype}"
        if not pd.api.types.is_integer_dtype(s) and not (np.floor(values) == values).all():
            return "expected whole numbers, found fractions"
    elif t in ("FLOAT", "NUMERIC"):
        if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            return f"expected numbers, got {s.dtype}"
    elif t == "BOOL":
        if not pd.api.types.is_bool_dtype(s):
            return f"expected true or false, got {s.dtype}"
    elif t in DATE_TYPES:
        if not pd.api.types.is_datetime64_any_dtype(s):
            return f"expected dates, got {s.dtype}"
        if getattr(s.dt, "tz", None) is not None:
            return "dates must have no time zone"
        if t == "DATE" and not values.empty and (values != values.dt.normalize()).any():
            return "a DATE column holds a time of day"
    elif t in ("LIST_INT", "LIST_STRING"):
        want = (int, np.integer) if t == "LIST_INT" else (str,)
        for v in values.head(1000):
            if not isinstance(v, (list, tuple, np.ndarray)) or not all(
                    isinstance(x, want) and not isinstance(x, bool) for x in v):
                return f"expected a list of {'integers' if t == 'LIST_INT' else 'strings'} in every cell"
    return ""


# --- Delivered names -> briefing names -----
# One map per delivered table. A delivered column that is not in a map and not in the briefing keeps
# its delivered name. Prices (list_price, discount_amount, package_discount_amount) and source,
# days_to_expiry and recorded_at are built by io.adapt_delivered, not renamed.
DELIVERED_RENAMES: dict[str, dict[str, str]] = {
    "customer": {"dob": "birth_date", "gender": "sex"},
    "dose_history": {
        "expect_date_overwritten": "expected_date", "dose_center_id": "center_id",
        "injection_center_region": "internal_region", "injection_center_province": "center_province",
        "patient_pay_source": "price_source",
    },
    "regimen": {"recommended_interval_days": "interval_days", "LoaiGianCach": "interval_type", "IDPhacDo": "regimen_id",
                "regimen_first_date": "regimen_first_use_date", "regimen_last_date": "regimen_last_use_date"},
    "center": {},
    "weekly_doses": {"injection_center_region": "internal_region"},
}
SEX_VALUES = {"male": "M", "female": "F"}
WEEKLY_CUSTOMER_TYPE_VALUES = {"le_only": "single", "hd_only": "package"}  # weekly_doses only
