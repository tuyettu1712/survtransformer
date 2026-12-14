"""Inputs of the Transformer model CQ-SurvFormer (data contract clause 4.2).

This file turns the shared model inputs of part 3 of the data contract (visits, spells, candidates, vaccine_disease)
and the customer table of part 2 into integer arrays, one row per waiting spell. The arrays have full names
(survformer_data.ARRAY_NAMES, shard format survformer_shards_v2):

* the history of the customer: the last ``max_visits`` visits that are in the provider's system on the start day of the
  spell (visit_date and entered_in_system_date on or before it), as disease and product tokens, a time-gap token, a
  source flag, the customer type and the date of the visit (the calendar features are looked up from the date inside
  the model);
* the candidates of the spell, as up to ``max_candidates`` query slots: one slot per disease (clause 3.4), with the
  reference dose, the candidate kind, the open planned dose, the history numbers of the disease and the due date;
* the labels: days to the next visit, whether a visit ended the spell, how many days of the spell were already over when
  the training window opened (days_before_training_start, left truncation), and which diseases were given
  (candidate_is_given).

Everything here is a pure function of its tables and of the explicit dates. Static features are computed at the
start date of the spell. The vocabularies and the validation customers are fitted on the training part only. The arrays hold
no customer ids, dose ids, prices, provinces, regions, weights or center fields: they are the only thing copied to the
cluster. The table that maps a row back to the customer stays on this computer (``SequenceData.row_map``).

Run on data: scripts/survformer_shards.py. Model: survformer.py. Training: survformer_training.py.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import contextlib
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from schedpred import config, groups
from schedpred.hazard_inputs import (HAZARD_VALIDATION_CUSTOMER_SEED, HAZARD_VALIDATION_CUSTOMER_SHARE,
                                     hazard_calendar_features_of_dates, hazard_is_validation_customer)
from schedpred.preprocess_inputs import visits_entered_by
from schedpred.survformer_data import SHARD_FORMAT

EPOCH_DAY = pd.Timestamp("2020-01-01")  # visit dates are stored as days since this date
GAP_BOUNDS = (1, 3, 7, 14, 21, 30, 45, 60, 90, 120, 180, 270, 365, 540, 730)  # upper bounds of the gap groups
N_GAP_TOKENS = 2 + len(GAP_BOUNDS) + 1  # 0 padding, 1 first visit, 2.. the groups, last: more than 730 days
TYPE_CODES = {"none": 0, "package": 1, "single": 2, "hybrid": 3}
SEX_CODES = {"M": 1, "F": 2}
CANDIDATE_KIND_CODES = {"series_in_progress": 1, "new_disease": 2, "no_series_open": 3}
CALENDAR_FEATURES = 7
DAYS_PER_MONTH = 30.4375
N_AGE_GROUPS = len(config.AGE_BIN_LABELS)
HAZARD_DAYS = 731  # hazard_001 .. hazard_731 (clause 5.2)


@dataclass(frozen=True)
class SequenceConfig:
    """Settings of the sequence arrays.

    max_visits: history length (the most recent visits are kept; the number of dropped visits is a feature of the model).
    max_candidates: query slots per row; a spell with more candidates gets extra rows (chunks) on test, and is cut on training
    (the cut is counted); with one candidate per disease there are about 30 candidates, so nothing is cut.
    max_diseases and max_products: tokens kept per visit. valid_share and valid_seed: the validation customers, the same
    hash function and constants as the hazard model. shuffle_seed: the random order of the rows (anonymity).
    """

    max_visits: int = 24
    max_candidates: int = 32
    max_diseases: int = 12
    max_products: int = 6
    valid_share: float = HAZARD_VALIDATION_CUSTOMER_SHARE
    valid_seed: int = HAZARD_VALIDATION_CUSTOMER_SEED
    shuffle_seed: int = 42


# ---------------------------------------------------------------------------------------------
# Vocabularies
# ---------------------------------------------------------------------------------------------
@dataclass
class Vocabulary:
    """Token tables fitted on the training part. Token 0 is padding and token 1 is "unseen"; real tokens start at 2.

    diseases: disease names; products: product (vaccine) id integers; regimens: regimen_id integers.
    Example: diseases ["Flu", "Measles"] -> "Flu" is token 2, "Measles" is token 3, "Mumps" (not in the list) is 1.
    """

    diseases: list = field(default_factory=list)
    products: list = field(default_factory=list)
    regimens: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self._dis = {d: i + 2 for i, d in enumerate(self.diseases)}
        self._prod = {int(p): i + 2 for i, p in enumerate(self.products)}
        self._reg = {int(r): i + 2 for i, r in enumerate(self.regimens)}

    def disease_token(self, name) -> int:
        return self._dis.get(name, 1)

    def product_token(self, vaccine_id) -> int:
        return 0 if pd.isna(vaccine_id) else self._prod.get(int(vaccine_id), 1)

    def regimen_token(self, regimen_id) -> int:
        return 0 if pd.isna(regimen_id) else self._reg.get(int(regimen_id), 1)

    def to_dict(self) -> dict:
        return {"diseases": list(self.diseases), "products": [int(p) for p in self.products],
                "regimens": [int(r) for r in self.regimens]}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocabulary":
        return cls(list(d["diseases"]), list(d["products"]), list(d["regimens"]))


def build_vocabularies(visits: pd.DataFrame, candidates: pd.DataFrame, train_customer_ids, train_spell_ids) -> Vocabulary:
    """Fit the vocabularies on the training part only.

    Input: the visits table (clause 3.2), the candidates table (clause 3.4), the customers and the spells of the
    training part. Output: a Vocabulary of diseases (from visits and candidates), products (from visits and from the
    reference doses of the candidates) and regimens. Example: a disease that only appears in a validation customer's visits
    is not in the vocabulary (token 1).
    """
    v = visits[visits.customer_id.isin(set(train_customer_ids))]
    c = candidates[candidates.spell_id.isin(set(train_spell_ids))]
    diseases = sorted({d for xs in v.diseases for d in xs} | set(c.disease.dropna()))
    products = sorted({int(p) for xs in v.vaccine_ids for p in xs} | {int(p) for p in c.product_id.dropna()})
    regimens = sorted({int(r) for r in c.regimen_id.dropna()})
    return Vocabulary(diseases, products, regimens)


def gap_token(gap_days) -> np.ndarray:
    """Time-gap token of the days since the previous visit (artificial time token, Pang et al. 2024).

    Input: days (NaN or negative for the first visit). Output: 1 for the first visit, otherwise 2 plus the index
    of the gap group (1, 2-3, 4-7, 8-14, 15-21, 22-30, 31-45, 46-60, 61-90, 91-120, 121-180, 181-270, 271-365,
    366-540, 541-730, more than 730). Example: 36 days -> the group 31-45 -> token 2 + 6 = 8.
    """
    g = np.asarray(gap_days, dtype=float)
    out = 2 + np.searchsorted(np.asarray(GAP_BOUNDS), np.nan_to_num(g, nan=0.0), side="left")
    return np.where(np.isnan(g) | (g < 1), 1, out).astype(np.int8)


def age_group_of(age_days) -> np.ndarray:
    """Age group index 0..15 from age in days (the 16 groups of config.AGE_BIN_LABELS)."""
    months = np.asarray(age_days, dtype=float) / DAYS_PER_MONTH
    edges = np.asarray(config.AGE_BIN_EDGES_MONTHS[1:], dtype=float)
    return np.minimum(np.searchsorted(edges, months, side="right"), N_AGE_GROUPS - 1).astype(np.int8)


def days_since_epoch(dates) -> np.ndarray:
    """Dates -> integer days since 2020-01-01 (empty dates -> -1)."""
    d = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    out = (d - EPOCH_DAY).dt.days
    return out.fillna(-1).to_numpy(dtype=np.int64)


def build_calendar_daily(first: str = "2020-01-01", last: str = "2027-12-31") -> np.ndarray:
    """Calendar features for every day from ``first`` to ``last`` (row 0 = 2020-01-01), float32 [days, 7].

    Columns: days to the Lunar New Year (signed, divided by 180), Tet holiday, public holiday, sine and cosine
    of the weekday, sine and cosine of the month. The holiday flags are the day-level calendar of the hazard
    model (hazard_inputs.hazard_calendar_features_of_dates). Example: 2025-01-27 has days_after_tet -2 -> first value -0.011.
    """
    days = pd.date_range(first, last, freq="D")
    f = hazard_calendar_features_of_dates(days)
    dow, month = f.day_of_week.to_numpy() * 2 * np.pi / 7, (f.month.to_numpy() - 1) * 2 * np.pi / 12
    return np.stack([f.days_after_tet.to_numpy() / 180.0, f.is_tet_holiday, f.is_public_holiday, np.sin(dow), np.cos(dow),
                     np.sin(month), np.cos(month)], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Visits and candidates as tokens
# ---------------------------------------------------------------------------------------------
def _pad_tokens(lists, width: int, token_of, dtype) -> tuple[np.ndarray, int]:
    """Lists of names -> an array [n, width] of tokens (0 padding). Returns the array and the count of cut tokens."""
    out = np.zeros((len(lists), width), dtype=dtype)
    cut = 0
    for i, xs in enumerate(lists):
        toks = [token_of(x) for x in xs]
        cut += max(0, len(toks) - width)
        out[i, :min(width, len(toks))] = toks[:width]
    return out, cut


def _tokens(series: pd.Series, token_of, dtype) -> np.ndarray:
    """Token of each value of a column, computed once per distinct value (categories or unique values); a missing value gets
    ``token_of(pd.NA)``."""
    na_token = token_of(pd.NA)
    if isinstance(series.dtype, pd.CategoricalDtype):
        look = np.array([token_of(c) for c in series.cat.categories] + [na_token], dtype=dtype)
        return look[series.cat.codes.to_numpy()]  # code -1 (missing) reads the last entry
    distinct = {c: token_of(c) for c in pd.unique(series.dropna())}
    return series.map(distinct).fillna(na_token).to_numpy(dtype=dtype)


def _integers(series: pd.Series, fill: int, low: int, high: int, dtype) -> np.ndarray:
    """A column that may hold missing values -> integers: missing -> ``fill``, then clipped to [low, high]."""
    x = pd.to_numeric(series, errors="coerce").astype("float64").fillna(fill)
    return x.clip(low, high).to_numpy(dtype=dtype)


def encode_candidate_rows(cands: pd.DataFrame, start_day, vocab: Vocabulary, cfg: SequenceConfig) -> pd.DataFrame:
    """One query record per candidate (one row per spell and disease, clause 3.4), in a fixed order.

    Input: the candidate rows (columns of clause 3.4; ``spell_id`` is optional), ``start_day`` (a dict spell_id -> start day
    number, or one day number for rows without spell_id), the vocabulary and the settings. Output: one row per candidate
    with the columns of the candidate_* arrays (disease_token, regimen_token, product_token, dose_number, kind_code, has_open_planned_dose,
    open_planned_dose_age_days (-1 if none), days_until_due_date and has_no_due_date, n_doses_received, days_since_last_dose
    (-1 if none), the four flags, days_until_waiting_end and has_waiting_end_date, is_given) and ``slot``, the rank of the
    candidate inside its spell (by disease token: the model has no slot position, so the order only has to be fixed). Example: the Td candidate of a spell that started on day 1000 with waiting_time_end_date on day 4650 has
    days_until_waiting_end 3650.
    """
    if "spell_id" not in cands:
        cands = cands.assign(spell_id="_")
    rec = cands.reset_index(drop=True).copy()
    start = _map_values(rec.spell_id, start_day).astype(np.int64) if isinstance(start_day, dict) else np.full(len(rec), int(start_day))
    rec["disease_token"] = _tokens(rec.disease, vocab.disease_token, np.int8)
    rec["regimen_token"] = _tokens(rec.regimen_id, vocab.regimen_token, np.int16)
    product = rec.product_id if "product_id" in rec else pd.Series(pd.NA, index=rec.index)
    rec["product_token"] = _tokens(product, vocab.product_token, np.int16)
    rec["dose_number"] = _integers(rec.dose_no, 0, 0, 31, np.int8)
    rec["kind_code"] = pd.Series(_map_values(rec.candidate_kind, CANDIDATE_KIND_CODES), index=rec.index).fillna(0).astype(np.int8)
    rec["has_open_planned_dose"] = _integers(rec.has_open_planned_dose, 0, 0, 1, np.int8)
    rec["open_planned_dose_age_days"] = _integers(rec.open_planned_dose_age_days, -1, -1, 32000, np.int16)
    due = pd.to_numeric(rec.days_until_due_date, errors="coerce").astype("float64")
    rec["has_no_due_date"] = due.isna().to_numpy(dtype=np.int8)
    rec["days_until_due_date"] = due.fillna(0).clip(-32000, 32000).to_numpy(dtype=np.int16)
    rec["n_doses_received"] = _integers(rec.n_doses_received, 0, 0, 127, np.int8)
    rec["days_since_last_dose"] = _integers(rec.days_since_last_dose, -1, -1, 32000, np.int16)
    for name in ("is_completed_regimen", "is_within_launched_age_range", "is_older_than_every_max_age", "has_waiting_time_regimen"):
        rec[name] = rec[name].fillna(False).astype(bool).astype(np.int8)
    end = pd.to_datetime(rec.waiting_time_end_date)
    rec["has_waiting_end_date"] = end.notna().to_numpy(dtype=np.int8)
    rec["days_until_waiting_end"] = np.where(end.notna(), days_since_epoch(end) - start, 0).clip(-32000, 32000).astype(np.int16)
    rec["is_given"] = _integers(rec.is_given_at_next_visit, 0, 0, 1, np.int8) if "is_given_at_next_visit" in rec else 0
    rec = rec.sort_values(["spell_id", "disease_token"], kind="stable")  # one candidate per spell and disease: the order is fixed
    rec["slot"] = rec.groupby("spell_id", sort=False, observed=True).cumcount()
    return rec.reset_index(drop=True)


# (array name, column of encode_candidate_rows, dtype) of the candidate arrays [rows, max_candidates]
CANDIDATE_ARRAYS = (
    ("candidate_disease_token", "disease_token", np.int8), ("candidate_regimen_token", "regimen_token", np.int16),
    ("candidate_product_token", "product_token", np.int16), ("candidate_dose_number", "dose_number", np.int8),
    ("candidate_kind_code", "kind_code", np.int8), ("candidate_has_open_planned_dose", "has_open_planned_dose", np.int8),
    ("candidate_open_planned_dose_age_days", "open_planned_dose_age_days", np.int16),
    ("candidate_days_until_due_date", "days_until_due_date", np.int16), ("candidate_has_no_due_date", "has_no_due_date", np.int8),
    ("candidate_n_doses_received", "n_doses_received", np.int8), ("candidate_days_since_last_dose", "days_since_last_dose", np.int16),
    ("candidate_is_completed_regimen", "is_completed_regimen", np.int8),
    ("candidate_is_within_launched_age_range", "is_within_launched_age_range", np.int8),
    ("candidate_is_older_than_every_max_age", "is_older_than_every_max_age", np.int8),
    ("candidate_has_waiting_time_regimen", "has_waiting_time_regimen", np.int8),
    ("candidate_days_until_waiting_end", "days_until_waiting_end", np.int16),
    ("candidate_has_waiting_end_date", "has_waiting_end_date", np.int8),
)


# ---------------------------------------------------------------------------------------------
# Arrays
# ---------------------------------------------------------------------------------------------
@dataclass
class SequenceData:
    """Everything the model needs, plus the table that stays on this computer.

    arrays: name -> numpy array, all with the same first dimension (rows in a random order);
    row_map: DataFrame row_index, first_row_of_spell, candidate_chunk, spell_id, customer_id, split_code, age_group (the candidate
    id of a slot is customer_id + "#" + disease, rebuilt by scripts/survformer_join.py): never copied to the cluster;
    vocab, stats (history filter, truncation, visit count percentiles, row counts).
    """

    arrays: dict
    row_map: pd.DataFrame
    vocab: Vocabulary
    stats: dict
    config: SequenceConfig


def history_window(visit_day: np.ndarray, entered_day: np.ndarray, customer_code: np.ndarray, first_index: np.ndarray,
                   spell_customer: np.ndarray, spell_start: np.ndarray, max_visits: int) -> tuple[np.ndarray, np.ndarray]:
    """The last ``max_visits + 1`` visits of each spell that are in the system on its start day (the history filter).

    Input: the visits sorted by (customer, visit day): visit_day, entered_day (never before the visit day) and
    customer_code; first_index (position of the first visit of each customer code); for each spell its customer code and start
    day; max_visits (L). A visit counts for a spell when its visit day and its entered day are on or before the start day.
    Output: (selected, n_eligible): ``selected`` [n, L + 1] holds positions in the sorted visits, -1 where there is none,
    right-aligned (the last column is the latest visit); the extra first column is only the visit before the window, used
    for the gap of the first visit in it. ``n_eligible`` [n] is the number of visits that count, whatever the window.
    The rule is the one of preprocess_inputs.visits_entered_by (visit_date and entered_in_system_date on or before the day), applied
    to every spell at once with its own start day: that shared function takes one day and resets the index, so it cannot be called
    for a million start days; tests/test_survformer_sequence.py checks that both give the same visits.
    The search looks at the last 2 * (L + 1) visits by date, so a spell whose recent visits are almost all entered late could lose
    an older eligible visit; build_sequences counts those spells in its stats (it should be 0).
    Example: visits on days 10, 20, 30 where the one on day 20 entered on day 50; a spell starting on day 40 sees days 10 and 30.
    """
    key = customer_code.astype(np.int64) * 100_000 + visit_day
    n_L = max_visits + 1
    width = 2 * n_L
    pos = np.searchsorted(key, spell_customer.astype(np.int64) * 100_000 + spell_start, side="right") - 1
    idx = pos[:, None] - (width - 1 - np.arange(width))[None, :]
    inside = (idx >= first_index[spell_customer][:, None]) & (idx >= 0)
    gi = np.where(inside, idx, 0)
    eligible = inside & (entered_day[gi] <= spell_start[:, None])
    rank_from_last = np.cumsum(eligible[:, ::-1], axis=1)[:, ::-1]  # 1 for the latest eligible visit, 2 for the one before, ...
    keep = eligible & (rank_from_last <= n_L)
    selected = np.full((len(spell_start), n_L), -1, dtype=np.int64)
    r, c = np.nonzero(keep)
    selected[r, n_L - rank_from_last[r, c]] = idx[r, c]
    entered_key = np.sort(customer_code.astype(np.int64) * 100_000 + entered_day)
    n_eligible = np.searchsorted(entered_key, spell_customer.astype(np.int64) * 100_000 + spell_start, side="right") - first_index[spell_customer]
    return selected, n_eligible


# ---------------------------------------------------------------------------------------------
# Step tracker, table sources and the build by groups of customers
# ---------------------------------------------------------------------------------------------
class NoTracker:
    """A tracker that records nothing: ``with tracker.step("name")`` does nothing."""

    def step(self, name: str):
        return contextlib.nullcontext()


class StepMemory:
    """Records, for each build step, the seconds and the peak resident memory of the process.

    A thread reads the resident memory (``ps -o rss=``, on Mac and Linux) every ``interval`` seconds; the peak of a step is the
    largest reading taken while it ran, with the readings at its start and end. A step name used several times (one per group of
    customers) adds its seconds and keeps the largest peak. The tracker only reads the process: it never changes an array.
    Example: ``with tracker.step("read_tables"): ...``; ``tracker.summary()`` gives a list of
    {"step", "seconds", "peak_memory_mib", "start_memory_mib", "end_memory_mib", "calls"}.
    """

    def __init__(self, interval: float = 0.2):
        import threading

        self.interval, self._lock, self._stop = interval, threading.Lock(), threading.Event()
        self._steps: dict[str, dict] = {}
        self._current: str | None = None
        self._peak_overall = 0.0
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    @staticmethod
    def _rss_mib() -> float:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout.strip()
        return float(out) / 1024.0 if out else 0.0

    def _sample(self) -> None:
        while not self._stop.is_set():
            self._record(self._rss_mib())
            self._stop.wait(self.interval)

    def _record(self, mib: float) -> None:
        with self._lock:
            self._peak_overall = max(self._peak_overall, mib)
            if self._current is not None:
                s = self._steps[self._current]
                s["peak_memory_mib"] = max(s["peak_memory_mib"], mib)

    @contextlib.contextmanager
    def step(self, name: str):
        start = self._rss_mib()
        with self._lock:
            s = self._steps.setdefault(name, {"step": name, "seconds": 0.0, "peak_memory_mib": 0.0, "start_memory_mib": start,
                                              "end_memory_mib": start, "calls": 0})
            s["calls"] += 1
            self._current = name
        self._record(start)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            end = self._rss_mib()
            self._record(end)
            with self._lock:
                s["seconds"] += time.perf_counter() - t0
                s["end_memory_mib"] = end
                self._current = None

    def summary(self) -> list[dict]:
        with self._lock:
            return [{**s, "seconds": round(s["seconds"], 2), "peak_memory_mib": round(s["peak_memory_mib"], 1),
                     "start_memory_mib": round(s["start_memory_mib"], 1), "end_memory_mib": round(s["end_memory_mib"], 1)}
                    for s in self._steps.values()]

    def peak_memory_mib(self) -> float:
        """The largest reading of the whole run, in MiB."""
        return round(self._peak_overall, 1)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


SPELL_COLUMNS = ("customer_id", "spell_id", "start_date", "end_date", "duration_days", "event", "split", "days_waited_at_origin",
                 "days_before_training_start")
VISIT_COLUMNS = ("customer_id", "visit_date", "source", "vaccine_ids", "diseases", "entered_in_system_date")
CUSTOMER_COLUMNS = ("customer_id", "birth_date", "sex", "first_package_date", "first_single_date")
CANDIDATE_COLUMNS = ("spell_id", "disease", "regimen_id", "dose_no", "product_id", "candidate_kind", "has_open_planned_dose",
                     "open_planned_dose_age_days", "days_until_due_date", "is_given_at_next_visit", "is_completed_regimen",
                     "n_doses_received", "days_since_last_dose", "is_within_launched_age_range", "is_older_than_every_max_age",
                     "has_waiting_time_regimen", "waiting_time_end_date")


class FrameSource:
    """The tables of a build held in memory as DataFrames (tests, synthetic data, small samples)."""

    def __init__(self, visits: pd.DataFrame, spells: pd.DataFrame, candidates: pd.DataFrame, customer: pd.DataFrame):
        self.visits, self.spells, self.candidates = visits, spells, candidates
        self.customer = customer.drop_duplicates("customer_id")

    def spell_table(self) -> pd.DataFrame:
        return self.spells

    def customer_ids(self) -> np.ndarray:
        return np.array(sorted(set(self.spells.customer_id) | set(self.visits.customer_id)), dtype=object)

    def customer_table(self, ids) -> pd.DataFrame:
        return self.customer[self.customer.customer_id.isin(ids)]

    def visit_table(self, ids) -> pd.DataFrame:
        return self.visits[self.visits.customer_id.isin(ids)]

    def candidate_table(self, spell_ids) -> pd.DataFrame:
        return self.candidates[self.candidates.spell_id.isin(spell_ids)]

    def vocabulary(self, train_customers, train_spells) -> "Vocabulary":
        return build_vocabularies(self.visits, self.candidates, train_customers, train_spells)


class ParquetSource:
    """The part 3 tables and the customer table read from Parquet files, only the columns the build uses, with compact types.

    Candidate columns come as small integers and categories (spell_id, disease, candidate_kind), so a block of 50,000 customers
    takes about 150 MB instead of several GB; customers, visits and candidates are read per group of customers. ``only_customers``
    (a set) keeps a sample of customers. Example: ``ParquetSource(part3_dir, part2_dir)``.
    """

    def __init__(self, part3_dir, part2_dir=None, only_customers=None):
        self.p3, self.p2 = Path(part3_dir), Path(part2_dir or part3_dir)
        self.only = None if only_customers is None else set(only_customers)

    def candidate_files(self) -> list[Path]:
        """The candidate table of the part 3 folder: candidates.parquet, or else every candidates_part_*.parquet in name order.

        The full population is written in parts of 25,000 customers (candidates_part_000.parquet, candidates_part_001.parquet, ...);
        a sample is one file. Both at once, or neither, stops the build. Example: a folder with three part files gives those three paths.
        """
        single, parts = self.p3 / "candidates.parquet", sorted(self.p3.glob("candidates_part_*.parquet"))
        if single.exists() and parts:
            raise ValueError(f"{self.p3} holds both candidates.parquet and {len(parts)} candidates_part files: keep one form")
        if not (single.exists() or parts):
            raise FileNotFoundError(f"no candidates.parquet or candidates_part_*.parquet in {self.p3}")
        return [single] if single.exists() else parts

    def _read(self, path, columns, filters=None, compact: dict | None = None) -> pd.DataFrame:
        """Read one Parquet file, or a list of files with the same columns as one table, with the columns, filters and compact types given."""
        table = pq.read_table([str(x) for x in path] if isinstance(path, list) else path, columns=list(columns), filters=filters)
        for name, dtype in (compact or {}).items():
            i = table.schema.get_field_index(name)
            col = table.column(i)
            table = table.set_column(i, name, col.dictionary_encode() if dtype == "category" else col.cast(dtype))
        mapper = {pa.int8(): pd.Int8Dtype(), pa.int16(): pd.Int16Dtype(), pa.int32(): pd.Int32Dtype()}
        return table.to_pandas(types_mapper=mapper.get, ignore_metadata=True)

    def spell_table(self) -> pd.DataFrame:
        sp = self._read(self.p3 / "spells.parquet", SPELL_COLUMNS)
        return sp if self.only is None else sp[sp.customer_id.isin(self.only)].reset_index(drop=True)

    def customer_ids(self) -> np.ndarray:
        ids = set(pq.read_table(self.p3 / "spells.parquet", columns=["customer_id"]).column(0).to_pylist())
        ids |= set(pq.read_table(self.p3 / "visits.parquet", columns=["customer_id"]).column(0).to_pylist())
        return np.array(sorted(ids if self.only is None else ids & self.only), dtype=object)

    def customer_table(self, ids) -> pd.DataFrame:
        return self._read(self.p2 / "customer.parquet", CUSTOMER_COLUMNS, filters=[("customer_id", "in", list(ids))])

    def visit_table(self, ids) -> pd.DataFrame:
        return self._read(self.p3 / "visits.parquet", VISIT_COLUMNS, filters=[("customer_id", "in", list(ids))])

    def candidate_table(self, spell_ids) -> pd.DataFrame:
        compact = {"spell_id": "category", "disease": "category", "candidate_kind": "category", "regimen_id": pa.int16(),
                   "dose_no": pa.int8(), "product_id": pa.int16(), "has_open_planned_dose": pa.int8(),
                   "open_planned_dose_age_days": pa.int16(), "days_until_due_date": pa.int32(), "is_given_at_next_visit": pa.int8(),
                   "n_doses_received": pa.int8(), "days_since_last_dose": pa.int32()}
        return self._read(self.candidate_files(), CANDIDATE_COLUMNS, filters=[("spell_id", "in", list(spell_ids))],
                          compact=compact)

    def vocabulary(self, train_customers, train_spells) -> "Vocabulary":
        """Fit the vocabulary on the training part, one row group at a time (the same sets as build_vocabularies)."""
        diseases, products, regimens = set(), set(), set()
        f = pq.ParquetFile(self.p3 / "visits.parquet")
        for g in range(f.num_row_groups):
            v = f.read_row_group(g, columns=["customer_id", "diseases", "vaccine_ids"]).to_pandas(ignore_metadata=True)
            v = v[v.customer_id.isin(train_customers)]
            diseases |= {d for xs in v.diseases for d in xs}
            products |= {int(p) for xs in v.vaccine_ids for p in xs}
        for path in self.candidate_files():
            f = pq.ParquetFile(path)
            for g in range(f.num_row_groups):
                c = f.read_row_group(g, columns=["spell_id", "disease", "regimen_id", "product_id"]).to_pandas(ignore_metadata=True)
                c = c[c.spell_id.isin(train_spells)]
                diseases |= set(c.disease.dropna())
                products |= {int(p) for p in c.product_id.dropna()}
                regimens |= {int(r) for r in c.regimen_id.dropna()}
        return Vocabulary(sorted(diseases), sorted(products), sorted(regimens))


def _map_values(series: pd.Series, mapping: dict) -> np.ndarray:
    """``series.map(mapping)`` for a text or category column, mapping each distinct value once."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        look = pd.Series(series.cat.categories).map(mapping).to_numpy()
        return look[series.cat.codes.to_numpy()]
    return series.map(mapping).to_numpy()


def build_sequences(visits: pd.DataFrame, spells: pd.DataFrame, candidates: pd.DataFrame, customer: pd.DataFrame,
                    vaccine_disease: pd.DataFrame, origin, train_start, cfg: SequenceConfig | None = None,
                    customers_per_group: int | None = None, tracker=None) -> SequenceData:
    """Build the arrays of every waiting spell (training and test) from tables held in memory.

    Input: the part 3 tables visits, spells, candidates and vaccine_disease (clauses 3.1 to 3.4), the customer table (birth_date,
    sex, first_package_date, first_single_date), the forecast origin and the first day of the training window (explicit, clause
    1.2), the settings, ``customers_per_group`` (None: one block; a number: one block per that many customers, the same arrays),
    ``tracker`` (a StepMemory or None). It calls ``build_sequences_from_source``; see there for the steps and an example.
    """
    return build_sequences_from_source(FrameSource(visits, spells, candidates, customer), origin, train_start, cfg,
                                       customers_per_group, tracker)


def build_sequences_from_source(source, origin, train_start, cfg: SequenceConfig | None = None,
                                customers_per_group: int | None = None, tracker=None) -> SequenceData:
    """Build the arrays of every waiting spell, block by block (one block = a group of customers).

    A visit enters the history of a spell only when it is in the system on the start day of the spell: visit_date and
    entered_in_system_date on or before it: a visit entered later was not known on that day and would leak later information.
    Steps: (1) read the spells, sort them by (customer_id, spell_id) (the same order in every mode), split the training customers
    into training and validation by the hash of the hazard model; (2) fit the vocabularies on the training part; (3) for each
    group of customers read their tables and build the block with ``_build_block``; (4) join the blocks (all base rows, then the
    extra test rows) and apply one seeded permutation to the rows. Because the order of the spells and the permutation do not
    depend on the grouping, the arrays are the same for every group size.
    Example: a customer with 3 visits (days 0, 30, 100) and a spell from day 100: the history holds 3 visits, the
    gap tokens are [first, 31-45 days group, 61-90 days group], padding on the left up to 24.
    """
    cfg = cfg or SequenceConfig()
    tracker = tracker or NoTracker()
    origin, train_start = pd.Timestamp(origin), pd.Timestamp(train_start)
    with tracker.step("read_spells"):
        sp = source.spell_table().sort_values(["customer_id", "spell_id"], kind="stable").reset_index(drop=True)
        sp["customer_id"] = sp.customer_id.astype(object)
        sp["spell_id"] = sp.spell_id.astype(object)
        valid = hazard_is_validation_customer(sp.customer_id, cfg.valid_share, cfg.valid_seed)
        sp["split_code"] = np.select([sp.split.eq("test"), valid], [2, 1], default=0).astype(np.int8)
        all_ids = source.customer_ids()
        cust_key = np.random.default_rng(cfg.shuffle_seed + 1).permutation(len(all_ids))
    with tracker.step("vocabulary"):
        train_part = sp[sp.split_code == 0]
        vocab = source.vocabulary(set(train_part.customer_id), set(train_part.spell_id))
    n_spells = len(sp)
    first_of = np.flatnonzero(np.r_[True, sp.customer_id.to_numpy()[1:] != sp.customer_id.to_numpy()[:-1]]) if n_spells else np.zeros(0, int)
    step = customers_per_group or max(1, len(first_of))
    bounds = [(int(first_of[i]), int(first_of[i + step]) if i + step < len(first_of) else n_spells) for i in range(0, len(first_of), step)]
    blocks, base_offset = [], 0
    for lo, hi in bounds:
        block = _build_block(source, sp.iloc[lo:hi].reset_index(drop=True), vocab, cfg, origin, all_ids, cust_key, base_offset, tracker)
        blocks.append(block)
        base_offset += hi - lo
    with tracker.step("join_blocks"):
        names = list(blocks[0]["base"]) if blocks else []
        arr = {k: np.concatenate([b["base"][k] for b in blocks] + [b["extra"][k] for b in blocks]) for k in names}
        for b in blocks:
            b["base"] = b["extra"] = None
        spell_id = np.concatenate([b["spell_id"][0] for b in blocks] + [b["spell_id"][1] for b in blocks]) if blocks else np.zeros(0, object)
        customer_id = np.concatenate([b["customer_id"][0] for b in blocks] + [b["customer_id"][1] for b in blocks]) if blocks else np.zeros(0, object)
        R = len(spell_id)
    with tracker.step("shuffle"):
        rng = np.random.default_rng(cfg.shuffle_seed)
        new_of_old = rng.permutation(R)  # old row -> new position
        order = np.empty(R, dtype=np.int64)
        order[new_of_old] = np.arange(R)
        for k in list(arr):  # one array at a time, so only two arrays are in memory together
            arr[k] = arr[k][order]
        for k in ("previous_spell_row", "first_row_of_spell"):
            arr[k] = np.where(arr[k] >= 0, new_of_old[np.maximum(arr[k], 0)], -1).astype(np.int64)
        arr["row_index"] = np.arange(R, dtype=np.int64)
        spell_id, customer_id = spell_id[order], customer_id[order]
    with tracker.step("row_map"):
        row_map = pd.DataFrame({"row_index": np.arange(R), "first_row_of_spell": arr["first_row_of_spell"],
                                "candidate_chunk": arr["candidate_chunk"], "spell_id": spell_id, "customer_id": customer_id,
                                "split_code": arr["split_code"], "age_group": arr["age_group"]})
        counts = np.concatenate([b["n_total"] for b in blocks]) if blocks else np.zeros(0, int)
        n_visits_by_customer = pd.Series(counts).groupby(sp.customer_id.to_numpy()).max()
        cand_sizes = np.concatenate([b["candidates_per_spell"] for b in blocks]) if blocks else np.zeros(0, int)
        n_train_spells = int((sp.split_code != 2).sum())
        n_cut = sum(b["n_spells_cut"] for b in blocks)
        train = arr["split_code"] == 0
        L = cfg.max_visits
        stats = {
            "history_filter": "visit_date and entered_in_system_date on or before the start day of the spell",
            "spells_with_history_window_too_short": sum(b["window_short"] for b in blocks),
            "truncation": {
                "positives_total": sum(b["truncation"][0] for b in blocks), "positives_lost": sum(b["truncation"][1] for b in blocks),
                "share_positives_lost": sum(b["truncation"][1] for b in blocks) / max(1, sum(b["truncation"][0] for b in blocks)),
                "positive_to_negative_after_truncation": sum(b["truncation"][2] for b in blocks) / max(1, sum(b["truncation"][3] for b in blocks))},
            "customers_with_history_cut": float((n_visits_by_customer > L).mean()) if n_spells else 0.0,
            "rows": int(R), "spells": int(n_spells), "rows_train": int(train.sum()),
            "rows_valid": int((arr["split_code"] == 1).sum()), "rows_test": int((arr["split_code"] == 2).sum()),
            "extra_test_rows": int(sum(b["n_extra"] for b in blocks)),
            "spells_with_visits_cut": float((counts > L).mean()) if n_spells else 0.0,
            "train_spells_with_candidates_cut": int(n_cut),
            "share_train_spells_with_candidates_cut": n_cut / max(1, n_train_spells),
            "visit_tokens_cut": {"diseases": sum(b["cut_dis"] for b in blocks), "products": sum(b["cut_prod"] for b in blocks)},
            "visits_per_spell_percentiles": {str(q): float(np.percentile(counts, q)) for q in (50, 75, 90, 95, 99, 99.9, 100)} if n_spells else {},
            "candidates_per_spell_percentiles": {str(q): float(np.percentile(cand_sizes, q)) for q in (50, 90, 99, 99.9, 100)} if len(cand_sizes) else {},
            "share_candidates_given_train": float(arr["candidate_is_given"][train].sum() / max(1, arr["candidate_is_real_slot"][train].sum())),
            "spells_without_history": sum(b["without_history"] for b in blocks),
            "candidate_slots_with_unseen_disease": sum(b["unseen_disease_slots"] for b in blocks),
            "customers_per_group": customers_per_group, "groups": len(blocks),
        }
    return SequenceData(arr, row_map, vocab, stats, cfg)


def _build_block(source, sp: pd.DataFrame, vocab: Vocabulary, cfg: SequenceConfig, origin: pd.Timestamp, all_ids: np.ndarray,
                 cust_key: np.ndarray, base_offset: int, tracker) -> dict:
    """The arrays of the spells of one group of customers, before the shuffle.

    Input: the source of tables, the spells of the group (already sorted and with split_code), the vocabulary, the settings, the
    origin, the sorted list of all customers and the anonymous keys, the row offset of this block (its base rows start at
    ``base_offset``; the extra rows of all blocks come after all base rows) and the tracker. Output: a dict with ``base`` (arrays of
    the spells, in the order of ``sp``), ``extra`` (arrays of the extra rows of test spells with more than max_candidates
    candidates), the spell and customer ids of each row, ``n_extra`` and the counts that build_sequences adds up for the statistics.
    The links previous_spell_row and first_row_of_spell already hold the global row numbers (before the shuffle).
    """
    L, K = cfg.max_visits, cfg.max_candidates
    ids = set(sp.customer_id)
    with tracker.step("read_block_tables"):
        cust = source.customer_table(ids).drop_duplicates("customer_id").set_index("customer_id")
        v = source.visit_table(ids)
        cands = source.candidate_table(set(sp.spell_id))
    codes_ids = sorted(set(sp.customer_id) | set(v.customer_id))
    codes = {c: i for i, c in enumerate(codes_ids)}
    birth = days_since_epoch(cust.birth_date.reindex(codes_ids))
    sex = np.array([SEX_CODES.get(x, 0) for x in cust.sex.reindex(codes_ids)], dtype=np.int8)

    with tracker.step("block_visits"):
        v = v.copy()
        v["code"] = v.customer_id.map(codes)
        v["day"] = days_since_epoch(v.visit_date)
        v["entered_day"] = np.maximum(days_since_epoch(v.entered_in_system_date), v.day.to_numpy())  # entry is never before the visit
        v = v.sort_values(["code", "day"], kind="stable").reset_index(drop=True)
        vc, vday, vent = v.code.to_numpy().astype(np.int64), v.day.to_numpy(), v.entered_day.to_numpy()
        first_index = np.searchsorted(vc, np.arange(len(codes)), side="left")
        v_dis, cut_dis = _pad_tokens(v.diseases, cfg.max_diseases, vocab.disease_token, np.int8)
        v_prod, cut_prod = _pad_tokens(v.vaccine_ids, cfg.max_products, vocab.product_token, np.int16)
        v_src = np.where(v.source.eq("provider"), 1, 2).astype(np.int8)

    with tracker.step("block_history"):
        scode = sp.customer_id.map(codes).to_numpy().astype(np.int64)
        start_day = days_since_epoch(sp.start_date)
        # customer type: the shared rule groups.customer_type_at (purchases on or before the cut date). The cut date is the start of
        # the spell for a training spell and the origin for a test spell, the same as the cut date of the state at the origin.
        cut_date = pd.Series(np.where(sp.split_code.to_numpy() == 2, origin, pd.to_datetime(sp.start_date).to_numpy()), dtype="datetime64[ns]")
        customer_type = groups.customer_type_at(sp.customer_id.map(cust.first_package_date).reset_index(drop=True),
                                                sp.customer_id.map(cust.first_single_date).reset_index(drop=True), cut_date)
        customer_type = customer_type.map(TYPE_CODES).to_numpy(dtype=np.int8)
        selected, n_total = history_window(vday, vent, vc, first_index, scode, start_day, L)
        all_real = selected >= 0
        day_w = np.where(all_real, vday[np.maximum(selected, 0)], 0)
        gap = np.full((len(sp), L), np.nan)
        both = all_real[:, 1:] & all_real[:, :-1]
        gap[both] = (day_w[:, 1:] - day_w[:, :-1])[both]  # days since the previous visit that counts; the first visit has none
        mask = all_real[:, 1:]
        gidx = np.maximum(selected[:, 1:], 0)
        hv = {
            "history_visit_day_number": np.where(mask, day_w[:, 1:], 0).astype(np.int32),
            "history_gap_token": np.where(mask, gap_token(gap), 0).astype(np.int8),
            "history_source_code": np.where(mask, v_src[gidx], 0).astype(np.int8),
            "history_customer_type": np.where(mask, customer_type[:, None], 0).astype(np.int8),
            "history_disease_tokens": np.where(mask[..., None], v_dis[gidx], 0).astype(np.int8),
            "history_product_tokens": np.where(mask[..., None], v_prod[gidx], 0).astype(np.int16),
            "history_is_real_visit": mask,
        }
        window_short = int((all_real.sum(1) < np.minimum(n_total, L + 1)).sum())
        age_days = (start_day - birth[scode]).astype(np.int32)
        rows = {
            "split_code": sp.split_code.to_numpy(), "duration_days": sp.duration_days.to_numpy().astype(np.int16),
            "has_visit_event": sp.event.to_numpy().astype(np.int8),
            "days_before_training_start": sp.days_before_training_start.to_numpy().astype(np.int16),
            "days_waited_at_origin": sp.days_waited_at_origin.fillna(0).to_numpy().astype(np.int16),
            "start_day_number": start_day.astype(np.int32), "age_days": age_days, "age_group": age_group_of(age_days),
            "sex": sex[scode], "visit_count": np.minimum(n_total, 32000).astype(np.int16),
            "customer_type_at_start": customer_type,  # at the cut date: the spell start (training) or the origin (test)
            **hv,
        }

    with tracker.step("block_candidate_rows"):
        spell_pos = {s: i for i, s in enumerate(sp.spell_id)}
        rec = encode_candidate_rows(cands, dict(zip(sp.spell_id, start_day)), vocab, cfg)
        del cands
        rec["spos"] = _map_values(rec.spell_id, spell_pos).astype(np.int64)
        rec = rec.drop(columns=["spell_id"])
        rec["chunk"] = (rec.slot // K).astype(np.int64)
        rec["lslot"] = (rec.slot % K).astype(np.int64)
        is_test = sp.split_code.to_numpy() == 2
        nt = ~is_test[rec.spos.to_numpy()]
        lab = rec.is_given.to_numpy()
        lost_pos = nt & (rec.chunk.to_numpy() > 0) & (lab == 1)
        kept = nt & (rec.chunk.to_numpy() == 0)
        truncation = (int((nt & (lab == 1)).sum()), int(lost_pos.sum()), int((kept & (lab == 1)).sum()), int((kept & (lab == 0)).sum()))
        candidates_per_spell = np.bincount(rec.spos.to_numpy(), minlength=len(sp))
        candidates_per_spell = candidates_per_spell[candidates_per_spell > 0]
        n_spells_cut = int(rec[(rec.chunk > 0) & ~is_test[rec.spos.to_numpy()]].spos.nunique())
        rec = rec[(rec.chunk == 0) | is_test[rec.spos.to_numpy()]]
        extra = rec[rec.chunk > 0].drop_duplicates(["spos", "chunk"])[["spos", "chunk"]].sort_values(["spos", "chunk"])
        ns, ne = len(sp), len(extra)
        rowlist = pd.concat([pd.DataFrame({"spos": np.arange(ns), "chunk": 0}), extra], ignore_index=True)
        rowlist["old_row"] = np.arange(len(rowlist))
        rec = rec.merge(rowlist[["spos", "chunk", "old_row"]], on=["spos", "chunk"])
        R = len(rowlist)
        spos_of_row = rowlist.spos.to_numpy()
        arr = {k: x[spos_of_row] for k, x in rows.items()}
        arr["candidate_chunk"] = rowlist.chunk.to_numpy().astype(np.int8)
        global_code = np.searchsorted(all_ids, sp.customer_id.to_numpy())
        arr["anonymous_customer_key"] = cust_key[global_code][spos_of_row].astype(np.int64)

    with tracker.step("block_candidate_arrays"):
        r_idx, s_idx = rec.old_row.to_numpy(), rec.lslot.to_numpy()
        for name, column, dtype in CANDIDATE_ARRAYS:
            a = np.zeros((R, K), dtype)
            a[r_idx, s_idx] = rec[column].to_numpy()
            arr[name] = a
        label = np.zeros((R, K), np.int8)
        label[r_idx, s_idx] = np.where(arr["split_code"][r_idx] == 2, 0, rec.is_given.to_numpy())
        arr["candidate_is_given"] = label
        real = np.zeros((R, K), bool)
        real[r_idx, s_idx] = True
        arr["candidate_is_real_slot"] = real
        del rec

    with tracker.step("block_links"):
        # the spell that ended where this one starts (for scheduled sampling); row numbers are global (before the shuffle)
        train_like = sp.split_code.to_numpy() < 2
        ends = pd.DataFrame({"customer_id": sp.customer_id, "end_day": days_since_epoch(sp.end_date), "event": sp.event,
                             "spos": np.arange(ns)})[train_like & (sp.event.to_numpy() == 1)]
        me = pd.DataFrame({"customer_id": sp.customer_id, "end_day": start_day, "spos": np.arange(ns)})
        link = me.merge(ends, on=["customer_id", "end_day"], suffixes=("", "_prev"), how="left")
        link = link[link.spos_prev.notna() & (link.spos != link.spos_prev)].drop_duplicates("spos")
        prev_spos = np.full(ns, -1, dtype=np.int64)
        prev_spos[link.spos.to_numpy()] = link.spos_prev.to_numpy().astype(np.int64)
        row_of_base = np.arange(ns, dtype=np.int64) + base_offset  # global row of the first row of each spell
        arr["previous_spell_row"] = np.where(prev_spos[spos_of_row] >= 0, row_of_base[np.maximum(prev_spos[spos_of_row], 0)], -1)
        arr["first_row_of_spell"] = row_of_base[spos_of_row]
    base = {k: x[:ns] for k, x in arr.items()}
    extra_rows = {k: x[ns:] for k, x in arr.items()}
    ids_of_row = (sp.spell_id.to_numpy()[spos_of_row], sp.customer_id.to_numpy()[spos_of_row])
    return {"base": base, "extra": extra_rows, "n_extra": ne, "spell_id": (ids_of_row[0][:ns], ids_of_row[0][ns:]),
            "customer_id": (ids_of_row[1][:ns], ids_of_row[1][ns:]), "n_total": n_total, "window_short": window_short,
            "truncation": truncation, "candidates_per_spell": candidates_per_spell, "n_spells_cut": n_spells_cut,
            "cut_dis": int(cut_dis), "cut_prod": int(cut_prod), "without_history": int((~mask[:, -1]).sum()),
            "unseen_disease_slots": int((arr["candidate_is_real_slot"] & (arr["candidate_disease_token"] == 1)).sum())}


def numeric_states_of_anchors(tables: dict, anchors: pd.DataFrame, origin, data_end, regimen_tables, disease_names: list):
    """The numeric states (due_dates_numeric.NumericState) at the start of the given spells, for scheduled sampling on the cluster.

    Input: the part 2 tables of the customers (customer, dose_history, regimen with product_id), anchors (columns customer_id,
    step_date = start of the spell, row_index = the shard row of that spell), the forecast origin, data_end, the RegimenTables and
    disease_names of due_dates.numeric_regimen_tables (day 0 = the origin). The state of each anchor comes from
    preprocess_inputs.states_at with the cut-off date = the start of the spell (real purchases and planned-dose rows known on
    that day only) and is converted by due_dates.numeric_state_of; an anchor with no provider visit by its day has no state.
    Output: (the list of NumericState, the list of row_index in the same order). Example: 3 anchors, one without a visit -> 2 states.
    """
    from schedpred import due_dates as dd
    from schedpred import preprocess_inputs as pi

    states = pi.states_at(tables, anchors[["customer_id", "step_date"]], origin, data_end)
    index = {(s.customer_id, pd.Timestamp(s.step_date).normalize()): s for s in states}
    numeric, rows = [], []
    for r in anchors.itertuples():
        state = index.get((r.customer_id, pd.Timestamp(r.step_date).normalize()))
        if state is not None:
            numeric.append(dd.numeric_state_of(state, regimen_tables, disease_names, origin)[0])
            rows.append(r.row_index)
    return numeric, rows


def manifest_of(data: SequenceData, origin, train_start) -> dict:
    """The manifest saved next to the shards: settings, counts and sizes (no ids of any kind)."""
    return {"format": SHARD_FORMAT, "origin": str(pd.Timestamp(origin).date()),
            "train_start": str(pd.Timestamp(train_start).date()), "epoch_day": str(EPOCH_DAY.date()),
            "config": asdict(data.config), "stats": data.stats,
            "n_days": HAZARD_DAYS, "n_gap_tokens": N_GAP_TOKENS, "calendar_features": CALENDAR_FEATURES,
            "n_age_groups": N_AGE_GROUPS, "train_start_day": int((pd.Timestamp(train_start) - EPOCH_DAY).days),
            "vocab_sizes": {"diseases": len(data.vocab.diseases) + 2, "products": len(data.vocab.products) + 2,
                            "regimens": len(data.vocab.regimens) + 2}}


# ---------------------------------------------------------------------------------------------
# Customer states (prediction)
# ---------------------------------------------------------------------------------------------
def encode_states(states, vocab: Vocabulary, cfg: SequenceConfig | None = None) -> dict:
    """Arrays (the same names and encodings as ``build_sequences``) for a list of due_dates.CustomerState.

    Input: the states and the vocabulary and settings of the run. The history is the visits whose visit_date and
    entered_in_system_date are on or before the last provider visit (the start of the open spell), the same filter as in
    training; the time gaps are computed from those visits before the last ``max_visits`` are kept, so the first visit of the
    window has the gap to the visit before it. Candidates beyond ``max_candidates`` become extra rows (chunks), so none
    is dropped. Output: a dict with the model arrays plus ``state_pos`` (the state of each row), ``candidate_chunk``,
    ``slot_candidate_ids`` and ``slot_diseases`` (lists per row and slot, for the output files).
    Example: a state with 40 candidate diseases gives 2 rows (32 + 8 slots) with the same history.
    """
    cfg = cfg or SequenceConfig()
    L, K = cfg.max_visits, cfg.max_candidates
    rows = {"state_pos": [], "chunk": [], "ids": [], "dis": []}
    hist = ("history_visit_day_number", "history_gap_token", "history_source_code", "history_customer_type",
            "history_disease_tokens", "history_product_tokens", "history_is_real_visit")
    cand = tuple(name for name, _, _ in CANDIDATE_ARRAYS) + ("candidate_is_given", "candidate_is_real_slot")
    cols = {n: [] for n in hist + cand + ("scalars",)}
    for pos, st in enumerate(states):
        start = pd.Timestamp(st.last_provider_visit)
        vis = visits_entered_by(st.visits, start).sort_values("visit_date")  # the one filter of every model
        n_vis = len(vis)
        days = days_since_epoch(vis.visit_date)
        gaps = np.r_[np.nan, np.diff(days)] if n_vis else np.zeros(0)  # gaps before the window is cut
        vis, days, gaps = vis.tail(L), days[-L:], gaps[-L:]
        start_day = int(days_since_epoch([start])[0])
        ctype = TYPE_CODES.get(str(st.static.get("customer_type_at_step_date", "none")), 0)
        n = len(vis)
        hv = {k: np.zeros(L, dtype=t) for k, t in (("history_visit_day_number", np.int32), ("history_gap_token", np.int8),
                                                    ("history_source_code", np.int8), ("history_customer_type", np.int8),
                                                    ("history_is_real_visit", bool))}
        dis = np.zeros((L, cfg.max_diseases), np.int8)
        prod = np.zeros((L, cfg.max_products), np.int16)
        if n:
            hv["history_visit_day_number"][L - n:] = days
            hv["history_gap_token"][L - n:] = gap_token(gaps)
            hv["history_source_code"][L - n:] = np.where(vis.source.eq("provider"), 1, 2)
            hv["history_customer_type"][L - n:] = ctype
            hv["history_is_real_visit"][L - n:] = True
            dis[L - n:], _ = _pad_tokens(vis.diseases, cfg.max_diseases, vocab.disease_token, np.int8)
            prod[L - n:], _ = _pad_tokens(vis.vaccine_ids, cfg.max_products, vocab.product_token, np.int16)
        age_days = int(start_day - int(days_since_epoch([st.birth_date])[0]))
        rec = encode_candidate_rows(st.candidates, start_day, vocab, cfg) if len(st.candidates) else None
        n_chunks = 1 if rec is None else max(1, int(rec.slot.max() // K + 1))
        for ch in range(n_chunks):
            sub = rec[(rec.slot // K) == ch] if rec is not None else None
            c = {name: np.zeros(K, dtype) for name, _, dtype in CANDIDATE_ARRAYS}
            c["candidate_is_given"] = np.zeros(K, np.int8)
            c["candidate_is_real_slot"] = np.zeros(K, bool)
            ids, dl = [None] * K, [None] * K
            if sub is not None and len(sub):
                sl = (sub.slot % K).to_numpy()
                for name, column, _ in CANDIDATE_ARRAYS:
                    c[name][sl] = sub[column].to_numpy()
                c["candidate_is_real_slot"][sl] = True
                for s_, cid, dd in zip(sl, sub.candidate_id, sub.disease):
                    ids[s_], dl[s_] = cid, dd
            rows["state_pos"].append(pos)
            rows["chunk"].append(ch)
            rows["ids"].append(ids)
            rows["dis"].append(dl)
            for k, x in hv.items():
                cols[k].append(x)
            cols["history_disease_tokens"].append(dis)
            cols["history_product_tokens"].append(prod)
            for k, x in c.items():
                cols[k].append(x)
            cols["scalars"].append((start_day, age_days, SEX_CODES.get(st.static.get("sex"), 0), ctype, int(st.days_waited),
                                    min(n_vis, 32000), int(age_group_of([age_days])[0])))
    out = {k: np.stack(v) for k, v in cols.items() if k != "scalars" and len(v)}
    sc = np.array(cols["scalars"], dtype=np.int64).reshape(-1, 7)
    for i, name in enumerate(("start_day_number", "age_days", "sex", "customer_type_at_start", "days_waited_at_origin",
                              "visit_count", "age_group")):
        out[name] = sc[:, i].astype(np.int32 if name in ("start_day_number", "age_days") else np.int16)
    n_rows = len(rows["state_pos"])
    out["duration_days"] = np.ones(n_rows, np.int16)
    out["has_visit_event"] = np.zeros(n_rows, np.int8)
    out["days_before_training_start"] = np.zeros(n_rows, np.int16)
    out["split_code"] = np.full(n_rows, 2, np.int8)
    out["state_pos"] = np.array(rows["state_pos"], dtype=np.int64)
    out["candidate_chunk"] = np.array(rows["chunk"], dtype=np.int8)
    out["slot_candidate_ids"] = rows["ids"]
    out["slot_diseases"] = rows["dis"]
    return out
