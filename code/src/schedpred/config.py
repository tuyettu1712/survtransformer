"""Fixed dates and settings for the project. The ONE place to change them.

Values come from the data specification of the delivery (sheets B_Tham_so, B_Quy_uoc).

Date convention: ``FORECAST_ORIGIN`` is the last day whose information is known
(the origin is the *end* of that day). A fact dated ``d`` is known at the origin
iff ``d <= FORECAST_ORIGIN``; for timestamps, iff ``ts < FORECAST_ORIGIN + 1 day``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# --- Paths -----------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # the code/ folder (the Git repository)
RESEARCH_PROJECT_ROOT = PROJECT_ROOT.parent  # the research project folder that holds code/ and data/
DATA_DIR = RESEARCH_PROJECT_ROOT / "data"  # outside the repository, never committed
RAW_DIR = DATA_DIR / "raw"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
PROCESSED_DIR = DATA_DIR / "processed"  # derived tables; never committed
SCHEMA_DIR = DATA_DIR / "schema"  # data_spec.md and the table descriptions; never committed

# --- Reproducibility -------------------------------------------------------

SEED = 6140

# --- Dates (project rules 4.6, data_spec "Parameters") -------------------------

HISTORY_START = pd.Timestamp("2022-01-01")  # earliest data the data provider aims to deliver
DATA_END = pd.Timestamp("2026-10-31")

SAMPLE_START = pd.Timestamp("2023-11-01")  # population window for sampling
SAMPLE_END = pd.Timestamp("2026-10-31")

TRAIN_START = pd.Timestamp("2023-11-01")  # training labels / person-time
TRAIN_END = pd.Timestamp("2025-10-31")

FORECAST_ORIGIN = pd.Timestamp("2025-10-31")  # end of this day
EXTRACTION_DATE = pd.Timestamp("2026-12-10")  # the day the regimen table was extracted (is_active refers to it)
FIRST_FORECAST_DAY = FORECAST_ORIGIN + pd.Timedelta(days=1)  # 2025-11-01

TEST_START = pd.Timestamp("2025-11-01")
TEST_END = pd.Timestamp("2026-10-31")
HORIZON_MONTHS = (3, 6, 9, 12)

CALENDAR_START = pd.Timestamp("2021-01-04")  # first Monday in calendar_week
CALENDAR_END = pd.Timestamp("2027-12-31")

# Mùng 1 Tết (data_spec B_3, column tet_date).
TET_DATES = {
    2021: pd.Timestamp("2021-02-12"),
    2022: pd.Timestamp("2022-02-01"),
    2023: pd.Timestamp("2023-01-22"),
    2024: pd.Timestamp("2024-02-10"),
    2025: pd.Timestamp("2025-01-29"),
    2026: pd.Timestamp("2026-02-17"),
    2027: pd.Timestamp("2027-02-06"),
}

# --- Sampling (data_spec "Parameters") -------------------------------------

N_TOTAL = 500_000
N_MIN_CELL = 1_000
N_MIN_GROUP = 10_000
STRATA_SEP = "|"  # strata_id = cohort|age_bin|internal_region|customer_type

# --- Cohorts (project rules 8f): years run 1 Nov -> 31 Oct ---------------------
# Customers who first came before 2023-11-01 are split by activity in the 2 years before
# the origin: "before_2023" if active at the provider then, "returning" if they only came
# back after the origin. The other cohorts are the year of the first visit.

ACTIVE_WINDOW = (pd.Timestamp("2023-11-01"), pd.Timestamp("2025-10-31"))  # "active" for cohorts / groups
YEAR_COHORTS = (  # (label, first day inclusive, last day inclusive)
    ("2023_24", pd.Timestamp("2023-11-01"), pd.Timestamp("2024-10-31")),
    ("2024_25", pd.Timestamp("2024-11-01"), pd.Timestamp("2025-10-31")),
    ("2025_26", pd.Timestamp("2025-11-01"), pd.Timestamp("2026-10-31")),
)
COHORT_LABELS = ("before_2023", "returning") + tuple(c[0] for c in YEAR_COHORTS)
# Customer groups at an origin (project rules 8m). new + returning = bottom-up component 3.
CUSTOMER_GROUPS = ("tracked", "new", "returning", "inactive")

# --- Age bins (data_spec conventions, 16 bins) -----------------------------
# Lower bound included, upper bound excluded, in completed months of age.

AGE_BIN_EDGES_MONTHS = (0, 1, 2, 3, 4, 6, 9, 12, 18, 24, 48, 72, 180, 216, 420, 780)
AGE_BIN_LABELS = (
    "0-1m", "1-2m", "2-3m", "3-4m", "4-6m", "6-9m", "9-12m", "12-18m", "18-24m",
    "2-4y", "4-6y", "6-15y", "15-18y", "18-35y", "35-65y", "65+",
)
assert len(AGE_BIN_LABELS) == len(AGE_BIN_EDGES_MONTHS) == 16

# --- Category values -------------------------------------------------------

# customer_type has two meanings (project rules 8g2): at a date (feature) and lifetime (strata
# only). Both use these labels; "none" = no purchase yet / ever. B_7 at a dose date never has none.
CUSTOMER_TYPES = ("package", "single", "hybrid", "none")
PAYMENT_TYPES = ("package", "single")
SOURCES = ("internal", "external")  # delivered as is_external 0/1
PRICE_SOURCES = ("contract", "invoice_session", "invoice_date", "none")
SEXES = ("M", "F")
# Only for data checks, never for features/labels/state at the origin (project rules 8b).
DOSE_STATUSES = ("completed", "external", "open", "closed", "cancelled", "swapped", "refunded")
DISEASE_SEP = " | "

def known_at(ts: pd.Series | pd.Timestamp, origin: pd.Timestamp = FORECAST_ORIGIN):
    """True where a date/timestamp is known at the end of ``origin`` day."""
    return ts < origin.normalize() + pd.Timedelta(days=1)



# --- Preprocessing of the delivery (module preprocess) -----------------------------------------
# Delivered files are found by these prefixes (never by a full name, so no forbidden word is written here).
DELIVERED_PREFIXES = {
    "customer": "tbl_khach_hang", "dose_history": "tbl_lichsutiem_daily", "regimen": "tbl_phacdo",
    "center": "tbl_trung_tam", "weekly_doses": "tbl_wkly_doses",
}
HOLIDAY_WORKBOOK = "fct_lich_nghi_le_weekly.xlsx"
HOLIDAY_SHEET = "fct_lich_nghi_le"
# Overall weight until the provider delivers one per stratum (data contract clause 2.4).
POPULATION_TOTAL = 7_189_879
SAMPLE_TOTAL = 500_000
OVERALL_WEIGHT = POPULATION_TOTAL / SAMPLE_TOTAL  # 14.38
# Price filling: (name, key columns, window in days) in the order they are tried.
PRICE_FILL_LEVELS = (
    ("regimen_dose_30d", ("regimen_id", "dose_no"), 30), ("regimen_dose_90d", ("regimen_id", "dose_no"), 90),
    ("regimen_dose_365d", ("regimen_id", "dose_no"), 365), ("regimen_30d", ("regimen_id",), 30),
    ("regimen_365d", ("regimen_id",), 365), ("disease_30d", ("disease_list",), 30),
    ("disease_365d", ("disease_list",), 365),
)
PRICE_POOL_START = pd.Timestamp("2017-01-01")  # doses dated earlier are not used as price evidence

# Regimen use dates and age limits (preprocess_regimen.derive_use_dates and cap_max_age).
VIETNAM_UTC_OFFSET = pd.Timedelta(hours=7)  # regimen_created_at is stored in UTC; its day is taken in Vietnam
NO_STOP_DATE = pd.Timestamp("2099-12-31")  # last use date of a regimen still in use at the extraction (no stop day)
MAX_AGE_LIMIT_DAYS = 40_177  # 110 years: a delivered maximum age above this means no limit
NO_MAX_AGE_DAYS = 54_750  # 150 years: the one value stored for "no maximum age"


# The regimen table delivered on 2026-12-12 spells one disease differently from the dose table (the doses keep the old text). The cleaning renames the
# regimen's text to the dose table's text, so one disease has one name in every table.
DISEASE_NAME_ALIASES = {
    "Viêm phối, viêm màng não, nhiễm khuẩn huyết...do phế cầu": "Viêm phổi, viêm mũi họng, viêm màng não mủ do phế cầu",
}
