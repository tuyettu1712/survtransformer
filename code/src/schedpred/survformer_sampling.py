"""The numeric provider of live scheduled sampling for CQ-SurvFormer (runs on the cluster).

This file needs only numpy (and the cluster files survformer_data.py and due_dates_numeric.py): no pandas, no customer id,
price or center name. It reads the numeric pack written next to the shards by scripts/survformer_shards.py --numeric-only
(the state of each customer at the start of each training and validation spell, keyed by row_index) and gives
survformer_training.scheduled_sampling_batch the two functions it calls:

* ``can_substitute(row)`` and ``max_steps[row]``: the row is a training or validation row (the first chunk of its spell)
  whose previous spell (``previous_spell_row``) has a packed state; ``max_steps`` (1 to MAX_STEPS) is how many of its true
  visits, counted back from the one that starts the row, can be replaced, as each of them needs the packed state of the spell
  before it. Validation rows are allowed so that the validation loss can also be measured with the history replaced by the
  model's predictions; the training loop itself only picks training rows. No row has a second chunk: candidates are per
  disease and the vocabulary has at most 31 diseases, fewer than the 32 slots;
* ``anchor(row, k)``, ``start(anchor)``, ``advance(state, inputs, day, given_slots)`` and ``finish(row, predicted_day)``:
  replace the last k true visits of a row one after another (survformer_training.scheduled_sampling_batch calls the model
  between the steps). The state of the anchor row (k spells back) is moved forward by each predicted visit with
  due_dates_numeric.update_numeric (the one numeric copy of the candidate rules and of the customer type, clauses 3.4 to 3.6
  of the data contract) and encoded into the same arrays as survformer_sequence.encode_states on the Mac
  (tests/test_survformer_sampling.py checks that they are equal). The history is the history of the anchor row plus the
  predicted visits. The labels are those of the first true visit after the last predicted visit, with the duration counted
  from the predicted day: when the prediction falls on or after the next true visit (a late guess) the label moves to the
  true visit after it, and to a censored spell (has_visit_event 0) when the data has no later visit;
* ``substitute(row, day, given_slots)``: the same with k = 1, for a single predicted visit.

Example (illustrative): the previous spell starts on day 10, the true visit that starts this spell is on day 40 and the next
true visit on day 100. The model predicts a visit 25 days after day 10 (day 35) with flu and hepatitis B. The row becomes a
spell that starts on day 35 and lasts 100 - 35 = 65 days, with the candidates of the customer after those two doses. Had the
model predicted day 120 and the true visit after day 100 been on day 150, the row would start on day 120 and last 30 days.

Day numbers: the shards count days from the epoch of the manifest (2020-01-01); the numeric pack counts them from its
reference day (the forecast origin, 2025-10-31). ``day_offset`` converts one into the other.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from schedpred import due_dates_numeric as dn
from schedpred import survformer_data as sd

# Copies of the encoding constants of survformer_sequence.py and config.py, which import pandas and cannot run on the
# cluster. tests/test_survformer_sampling.py checks that each copy equals its original.
GAP_BOUNDS = (1, 3, 7, 14, 21, 30, 45, 60, 90, 120, 180, 270, 365, 540, 730)
AGE_BIN_EDGES_MONTHS = (0, 1, 2, 3, 4, 6, 9, 12, 18, 24, 48, 72, 180, 216, 420, 780)
DAYS_PER_MONTH = 30.4375
SOURCE_CODE_PROVIDER = 1
# candidate kind: numeric code (dn.KIND_NEW_DISEASE 0, dn.KIND_NO_SERIES_OPEN 1, dn.KIND_SERIES_IN_PROGRESS 2) -> shard code
# (survformer_sequence.CANDIDATE_KIND_CODES: series_in_progress 1, new_disease 2, no_series_open 3)
SHARD_KIND_CODE = np.array([2, 3, 1], dtype=np.int8)
# outcomes of an attempted substitution, counted by NumericProvider.counts
COUNT_NAMES = ("substituted", *(f"substituted_k{k}" for k in range(1, 4)), "late_guess", "refused_after_730_days",
               "refused_after_data_end", "refused_no_known_slot", "lost_labels")
MAX_STEPS = 3  # true visits replaced at most in one row: the chain steps the evaluation scores
# candidate arrays stored as int16 in the shards (survformer_sequence.CANDIDATE_ARRAYS); the others are int8
INT16_CANDIDATE_ARRAYS = ("candidate_regimen_token", "candidate_product_token", "candidate_open_planned_dose_age_days",
                          "candidate_days_until_due_date", "candidate_days_since_last_dose", "candidate_days_until_waiting_end")


def gap_token(gap_days: int) -> int:
    """Time-gap token of the days since the previous visit, like survformer_sequence.gap_token.
    Example: 36 days -> group 31-45 -> 2 + 6 = 8; 0 days (or no previous visit, gap < 1) -> 1."""
    if gap_days < 1:
        return 1
    return int(2 + np.searchsorted(np.asarray(GAP_BOUNDS), gap_days, side="left"))


def age_group(age_days: int) -> int:
    """Age group 0..15 from the age in days, like survformer_sequence.age_group_of. Example: 400 days (13.1 months) -> 7."""
    edges = np.asarray(AGE_BIN_EDGES_MONTHS[1:], dtype=float)
    return int(min(np.searchsorted(edges, age_days / DAYS_PER_MONTH, side="right"), len(AGE_BIN_EDGES_MONTHS) - 1))


def _days_between(first: str, second: str) -> int:
    """Days from the date ``first`` to the date ``second`` (ISO text). Example: 2020-01-01 to 2025-10-31 -> 2130."""
    return int((np.datetime64(second, "D") - np.datetime64(first, "D")).astype(np.int64))


class TokenLookup:
    """Token of each disease column, product id and regimen id of the numeric tables, from the vocabulary of the run.

    Token 0 is padding (a missing product), 1 "unseen", real tokens start at 2 (survformer_sequence.Vocabulary).
    Input: vocab (the dict of vocab.json), disease_names (numeric_meta.json: the name of each disease column).
    Example: vocab diseases ["Flu", "Measles"] and disease_names ["Flu", "Mumps"] -> column tokens [2, 1].
    """

    def __init__(self, vocab: dict, disease_names: list):
        position = {name: i + 2 for i, name in enumerate(vocab["diseases"])}
        self.column_token = np.array([position.get(name, 1) for name in disease_names], dtype=np.int64)
        known = self.column_token >= 2
        self.token_column = dict(zip(self.column_token[known].tolist(), np.where(known)[0].tolist()))
        self.products = np.array(sorted(int(p) for p in vocab["products"]), dtype=np.int64)
        self.regimens = np.array(sorted(int(r) for r in vocab["regimens"]), dtype=np.int64)

    @staticmethod
    def _tokens(sorted_ids: np.ndarray, ids) -> np.ndarray:
        """Token of each id: its position in ``sorted_ids`` + 2, 1 if it is not there, 0 for dn.NA_DAY (missing)."""
        ids = np.asarray(ids, dtype=np.int64)
        pos = np.minimum(np.searchsorted(sorted_ids, ids), max(len(sorted_ids) - 1, 0))
        found = (len(sorted_ids) > 0) & (sorted_ids[pos] == ids) if len(sorted_ids) else np.zeros(len(ids), bool)
        return np.where(ids == dn.NA_DAY, 0, np.where(found, pos + 2, 1))

    def product_tokens(self, product_ids) -> np.ndarray:
        return self._tokens(self.products, product_ids)

    def regimen_tokens(self, regimen_ids) -> np.ndarray:
        return self._tokens(self.regimens, regimen_ids)


def encode_candidates(candidates: dict, tables: dn.RegimenTables, lookup: TokenLookup, spell_start_day: int,
                      n_slots: int) -> dict:
    """The candidate_* arrays of one row from the candidates of a NumericState (the numeric twin of
    survformer_sequence.encode_candidate_rows for one spell).

    Input: the candidates dict of candidates_numeric, the regimen tables, the token lookup, spell_start_day (numeric day of
    the start of the spell: days_until_waiting_end counts from it), n_slots (32). Slots are ordered by disease token (ties:
    disease column, that is the disease name). Output: dict name -> array [n_slots] for every candidate_* array of the
    shards except candidate_is_given; missing values are encoded as in the shards (days_since_last_dose -1, no due date 0
    with candidate_has_no_due_date 1, ...). Raises ValueError when there are more candidates than slots.
    Example: a new_disease candidate of flu gets candidate_kind_code 2 and candidate_dose_number 1.
    """
    na = dn.NA_DAY
    columns = np.where(candidates["is_candidate"])[0]
    if len(columns) > n_slots:
        raise ValueError(f"{len(columns)} candidates do not fit in {n_slots} slots")
    tokens = lookup.column_token[columns]
    columns = columns[np.lexsort((columns, tokens))]
    n = len(columns)

    def take(name):
        return np.asarray(candidates[name])[columns]

    def number(name, fill, low, high):
        x = take(name).astype(np.int64)
        return np.clip(np.where(x == na, fill, x), low, high)

    due = take("days_until_due_date").astype(np.int64)
    end = take("waiting_time_end_day").astype(np.int64)
    values = {
        "candidate_disease_token": lookup.column_token[columns],
        "candidate_regimen_token": lookup.regimen_tokens(tables.regimen_id[take("regimen_row")]),
        "candidate_product_token": lookup.product_tokens(take("product_id")),
        "candidate_dose_number": np.clip(take("dose_no"), 0, 31),
        "candidate_kind_code": SHARD_KIND_CODE[take("kind").astype(np.int64)],
        "candidate_has_open_planned_dose": take("has_open_planned_dose").astype(np.int8),
        "candidate_open_planned_dose_age_days": number("open_planned_dose_age_days", -1, -1, 32000),
        "candidate_days_until_due_date": np.clip(np.where(due == na, 0, due), -32000, 32000),
        "candidate_has_no_due_date": (due == na),
        "candidate_n_doses_received": np.clip(take("n_doses_received"), 0, 127),
        "candidate_days_since_last_dose": number("days_since_last_dose", -1, -1, 32000),
        "candidate_is_completed_regimen": take("is_completed_regimen"),
        "candidate_is_within_launched_age_range": take("is_within_launched_age_range"),
        "candidate_is_older_than_every_max_age": take("is_older_than_every_max_age"),
        "candidate_has_waiting_time_regimen": take("has_waiting_time_regimen"),
        "candidate_days_until_waiting_end": np.clip(np.where(end == na, 0, end - spell_start_day), -32000, 32000),
        "candidate_has_waiting_end_date": (end != na),
    }
    out = {}
    for name, value in values.items():
        a = np.zeros(n_slots, dtype=np.int16 if name in INT16_CANDIDATE_ARRAYS else np.int8)
        a[:n] = value
        out[name] = a
    real = np.zeros(n_slots, dtype=bool)
    real[:n] = True
    out["candidate_is_real_slot"] = real
    return out



class NumericProvider:
    """Live scheduled sampling from the numeric pack (the provider of survformer_training.train).

    Input: arrays (all rows of the shards, survformer_data.load_shards), pack, tables and meta (survformer_data.load_numeric_pack),
    vocab (vocab.json) and manifest (manifest.json) of the shards. ``counts`` keeps how often each outcome happened: substituted
    (and substituted_k1 to substituted_k3 by the number of replaced visits), late_guess (a substituted row whose label moved to
    a later true visit), refused_after_data_end (the last predicted day is at or after the end of the customer's data),
    refused_no_known_slot (no given slot is a candidate of the state), lost_labels (diseases given at the labelled true visit
    that are not candidates on the predicted day); survformer_training.scheduled_sampling_batch adds refused_after_730_days.
    ``take_counts`` returns them and starts again at 0.
    Example: provider = load_provider(numeric_dir, arrays, manifest, vocab); provider.substitute(row, 25, np.array([3, 7])).
    """

    def __init__(self, arrays: dict, pack: dict, tables: dn.RegimenTables, meta: dict, vocab: dict, manifest: dict):
        self.arrays, self.pack, self.tables = arrays, pack, tables
        self.lookup = TokenLookup(vocab, meta["disease_names"])
        self.day_offset = _days_between(manifest["epoch_day"], meta["reference_day"])  # shard day = numeric day + offset
        self.train_start_day = int(manifest["train_start_day"])
        self.n_slots = arrays["candidate_disease_token"].shape[1]
        self.counts = dict.fromkeys(COUNT_NAMES, 0)
        n = len(arrays["row_index"])
        self.state_position = np.full(n, -1, dtype=np.int64)  # position in the pack of the state of each row, -1 if none
        self.state_position[pack["row_index"]] = np.arange(len(pack["row_index"]))
        previous = arrays["previous_spell_row"].astype(np.int64)
        self.previous = previous
        # max_steps: how many spells back, each with a packed state, from 0 (not substitutable) to MAX_STEPS
        own = np.isin(arrays["split_code"], (0, 1)) & (arrays["candidate_chunk"] == 0)
        self.max_steps = np.zeros(n, dtype=np.int8)
        back, alive = np.arange(n), own.copy()
        for k in range(1, MAX_STEPS + 1):
            back = np.where(alive, previous[back], -1)
            alive &= (back >= 0) & (self.state_position[np.maximum(back, 0)] >= 0)
            self.max_steps[alive] = k
        self.is_substitutable = self.max_steps > 0
        # the next spell of the same customer (the inverse of previous_spell_row), for the labels of late guesses
        self.next_row = np.full(n, -1, dtype=np.int64)
        first = (arrays["candidate_chunk"] == 0) & (previous >= 0)
        self.next_row[previous[first]] = np.where(first)[0]
        shard_day = arrays["start_day_number"][pack["row_index"]].astype(np.int64)
        wrong = int((pack["step_day"].astype(np.int64) + self.day_offset != shard_day).sum())
        if wrong:
            raise ValueError(f"{wrong} packed states do not start on the start day of their shard row: pack and shards differ")

    def can_substitute(self, row: int) -> bool:
        """True when the row is a training or validation row whose previous spell has a packed state."""
        return bool(self.is_substitutable[row])

    def take_counts(self) -> dict:
        """The counts since the last call, which then start again at 0. Example: {"substituted": 120, ...}."""
        out, self.counts = self.counts, dict.fromkeys(COUNT_NAMES, 0)
        return out

    def anchor(self, row: int, k: int) -> int:
        """The row k spells before ``row``: its packed state is where k predicted visits start. Example: anchor(r, 1) is the
        previous row of r."""
        for _ in range(k):
            row = int(self.previous[row])
        return row

    def start(self, anchor: int) -> dn.NumericState:
        """The packed state at the start of the anchor row."""
        return sd.unpack_numeric_state(self.pack, int(self.state_position[anchor]), self.tables)

    def row_inputs(self, row: int) -> dict:
        """All arrays of one row (the model inputs from which a step predicts)."""
        return {name: self.arrays[name][row] for name in self.arrays}

    def advance(self, state: dn.NumericState, inputs: dict, day: int, given_slots) -> tuple[dn.NumericState, dict] | None:
        """One predicted visit: the state after it and the encoded arrays of the spell it starts, or None.

        Input: the state at the start of the current spell, the arrays of that spell (``inputs``: a shard row or the output of
        an earlier step), ``day`` (days after the start of the spell, at least 1) and ``given_slots`` (slot positions in the
        candidate arrays of ``inputs``). None when no given slot is a candidate of the state. Output: (new state, dict name ->
        the history arrays, the candidate arrays, start_day_number, age_days, age_group, customer_type_at_start, visit_count and
        days_waited_at_origin of the new spell).
        """
        predicted_day = int(inputs["start_day_number"]) + int(day)  # shard day number
        tokens = np.asarray(inputs["candidate_disease_token"])[np.asarray(given_slots, dtype=np.int64)]
        columns = sorted({self.lookup.token_column[t] for t in tokens.tolist() if t in self.lookup.token_column})
        columns = [c for c in columns if state.candidates["is_candidate"][c]]
        if not columns:
            self.counts["refused_no_known_slot"] += 1
            return None
        new = dn.update_numeric(self.tables, state, predicted_day - self.day_offset, columns)
        return new, self.encode_state(new, len(state.dose_regimen), inputs)

    def finish(self, row: int, encoded: dict, k: int) -> dict | None:
        """The labels of ``row`` after its last k true visits were replaced (``encoded``: the output of the last ``advance``).

        The target is the first true visit of the customer after the last predicted day (see ``labels``). None when the data
        of the customer ends on or before that day. Counts substituted, substituted_k<k> and late_guess.
        """
        out = self.labels(row, int(encoded["start_day_number"]), encoded["candidate_disease_token"], encoded["candidate_is_real_slot"])
        if out is None:
            self.counts["refused_after_data_end"] += 1
            return None
        self.counts["substituted"] += 1
        self.counts[f"substituted_k{k}"] += 1
        return out

    def substitute(self, row: int, day: int, given_slots) -> dict | None:
        """The arrays of ``row`` after its starting visit is replaced by one predicted visit (k = 1), or None to keep the true visit.

        Input: the row, ``day`` (days after the start of the previous spell, 1 to 730), ``given_slots`` (slot positions in the
        previous row's candidate arrays). None when no given slot is a candidate of the state or the data of the customer ends
        on or before the predicted day. Output: dict name -> the new values of that row for the arrays of ``advance`` and the
        labels duration_days, has_visit_event, days_before_training_start and candidate_is_given.
        """
        previous = self.anchor(row, 1)
        step = self.advance(self.start(previous), self.row_inputs(previous), day, given_slots)
        if step is None:
            return None
        out = step[1]
        labels = self.finish(row, out, 1)
        return None if labels is None else {**out, **labels}

    def encode_state(self, state: dn.NumericState, n_doses_before: int, previous) -> dict:
        """The input arrays of the state just after a predicted visit (the numeric twin of survformer_sequence.encode_states).

        Input: the state after dn.update_numeric (its step day is the predicted visit), the number of doses the state had before
        the visit (the doses after it are the doses of the visit), the spell before the visit: a row number of the shards
        or a dict of its arrays (its history is the history before the visit). The history is shifted one place to the left and the predicted visit is the last place: its diseases are the
        diseases of the given regimens, its products the products of the given doses (sorted, like update_candidates), the
        source is the provider and the gap is counted from the last visit of the previous row. Every real place of the history
        gets the customer type on the predicted day, as in encode_states. Output: dict name -> one row of values.
        """
        a, t = self.arrays, self.tables
        before = self.row_inputs(previous) if isinstance(previous, (int, np.integer)) else previous
        visit_day = state.step_day
        shard_day = visit_day + self.day_offset
        customer_type = dn.customer_type_code(state.first_package_day, state.first_single_day, visit_day)
        new_rows = state.dose_regimen[n_doses_before:]
        new_numbers = state.dose_no[n_doses_before:]
        disease_columns = np.where(t.disease_matrix[new_rows].any(axis=0))[0]  # columns are sorted by disease name
        products = t.product_id[new_rows, new_numbers - 1]
        products = np.unique(products[products != dn.NA_DAY])
        out = {}
        for name in ("history_visit_day_number", "history_gap_token", "history_source_code", "history_customer_type",
                     "history_disease_tokens", "history_product_tokens", "history_is_real_visit"):
            h = np.asarray(before[name])
            shifted = np.zeros_like(h)
            shifted[:-1] = h[1:]
            out[name] = shifted
        last_is_real = bool(before["history_is_real_visit"][-1])
        last_day = int(before["history_visit_day_number"][-1])
        out["history_visit_day_number"][-1] = shard_day
        out["history_gap_token"][-1] = gap_token(shard_day - last_day) if last_is_real else 1
        out["history_source_code"][-1] = SOURCE_CODE_PROVIDER
        out["history_is_real_visit"][-1] = True
        out["history_customer_type"] = np.where(out["history_is_real_visit"], customer_type, 0).astype(
            a["history_customer_type"].dtype)
        diseases = self.lookup.column_token[disease_columns][:out["history_disease_tokens"].shape[1]]
        out["history_disease_tokens"][-1] = 0
        out["history_disease_tokens"][-1, :len(diseases)] = diseases
        product_tokens = self.lookup.product_tokens(products)[:out["history_product_tokens"].shape[1]]
        out["history_product_tokens"][-1] = 0
        out["history_product_tokens"][-1, :len(product_tokens)] = product_tokens
        out.update(encode_candidates(state.candidates, t, self.lookup, visit_day, self.n_slots))
        age_days = visit_day - state.birth_day
        out.update(start_day_number=np.int32(shard_day), age_days=np.int32(age_days), age_group=np.int8(age_group(age_days)),
                   customer_type_at_start=np.int8(customer_type), days_waited_at_origin=np.int16(0),
                   visit_count=np.int16(min(int(before["visit_count"]) + 1, 32000)))
        return out

    def labels(self, row: int, predicted_day: int, disease_tokens: np.ndarray, is_real_slot: np.ndarray) -> dict | None:
        """The labels of the substituted row: the first true visit after the predicted day is the target.

        The spells of the customer are followed from ``row`` (next_row, same split) to the first one that ends after the
        predicted day: duration_days = its end - predicted day, has_visit_event = its own (0: censored at the end of the data);
        days_before_training_start = days the new spell starts before the training window (0 if later); candidate_is_given = 1
        on the slots whose disease was given at that true visit (matched by disease token). A given disease that is not a
        candidate on the predicted day is counted in lost_labels. None when the data of the customer ends on or before the
        predicted day (a spell censored before it, or a next spell outside the split).
        Example: start 40, duration 60 (next visit 100), predicted day 35 -> duration_days 65; predicted day 120 and the next
        spell (100 to 150) has a visit at its end -> duration_days 30, the doses of the visit on day 150 (a late guess).
        """
        a = self.arrays
        q = row
        while int(a["start_day_number"][q]) + int(a["duration_days"][q]) <= predicted_day:
            nxt = int(self.next_row[q])
            if not a["has_visit_event"][q] or nxt < 0 or a["split_code"][nxt] != a["split_code"][row]:
                return None
            q = nxt
        if q != row:
            self.counts["late_guess"] += 1
        given = a["candidate_disease_token"][q][(a["candidate_is_given"][q] == 1) & a["candidate_is_real_slot"][q]]
        is_given = (np.isin(disease_tokens, given) & is_real_slot).astype(a["candidate_is_given"].dtype)
        self.counts["lost_labels"] += int(len(given) - np.isin(given, disease_tokens[is_real_slot]).sum())
        return {"duration_days": np.int16(int(a["start_day_number"][q]) + int(a["duration_days"][q]) - predicted_day),
                "has_visit_event": a["has_visit_event"][q],
                "days_before_training_start": np.int16(max(0, self.train_start_day - predicted_day)),
                "candidate_is_given": is_given}


def load_provider(numeric_dir: Path, arrays: dict, manifest: dict, vocab: dict) -> NumericProvider:
    """Read the numeric pack of ``numeric_dir`` and build the provider for the shard arrays.

    Checks: the format of numeric_meta.json, the reference day of the pack equals the origin of the shards, and every packed
    state starts on the start day of its shard row. Example: load_provider(Path("pilot_50000_numeric"), arrays, manifest, vocab).
    """
    numeric_dir = Path(numeric_dir)
    meta = json.loads((numeric_dir / "numeric_meta.json").read_text())
    if meta.get("format") != "survformer_numeric_v1":
        raise ValueError(f"numeric pack {numeric_dir.name} has format {meta.get('format')!r}, expected 'survformer_numeric_v1'")
    if meta["reference_day"] != manifest["origin"]:
        raise ValueError(f"numeric pack day 0 is {meta['reference_day']}, the shards have origin {manifest['origin']}")
    pack, tables, meta = sd.load_numeric_pack(numeric_dir)
    return NumericProvider(arrays, pack, tables, meta, vocab, manifest)
