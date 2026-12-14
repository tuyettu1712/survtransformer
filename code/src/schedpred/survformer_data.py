"""Shards of the CQ-SurvFormer inputs: writing, reading and batching (numpy and torch only, no pandas).

A shard folder holds everything the training script needs and nothing that identifies a person:

* manifest.json: settings, row counts, class weights, vocabulary sizes;
* vocab.json: disease names, vaccine ids and regimen ids;
* calendar_daily.npz: calendar features for every day;
* shard_000.npz, shard_001.npz, ...: the arrays of ``survformer_data.ARRAY_NAMES``, one row per waiting spell, in a
  random order (row_index is the position of the row in the whole set).

The table that maps row_index back to customers (row_map.parquet) is written by scripts/survformer_shards.py in a
different folder and is never copied to the cluster.

Example: ``load_shards(folder)`` returns a dict name -> array with all rows; ``make_batch(arrays, rows, device)``
returns the tensors of a batch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

SHARD_FORMAT = "survformer_shards_v2"  # load_shards refuses a folder written in any other format (old names, old candidates)
ARRAY_NAMES = (
    "row_index", "first_row_of_spell", "candidate_chunk", "previous_spell_row", "anonymous_customer_key", "split_code",
    "duration_days", "has_visit_event", "days_before_training_start", "days_waited_at_origin", "start_day_number", "age_days",
    "age_group", "sex", "visit_count", "customer_type_at_start",
    "history_visit_day_number", "history_gap_token", "history_source_code", "history_customer_type",
    "history_disease_tokens", "history_product_tokens", "history_is_real_visit",
    "candidate_disease_token", "candidate_regimen_token", "candidate_product_token", "candidate_dose_number",
    "candidate_kind_code", "candidate_has_open_planned_dose", "candidate_open_planned_dose_age_days", "candidate_days_until_due_date",
    "candidate_has_no_due_date", "candidate_n_doses_received", "candidate_days_since_last_dose",
    "candidate_is_completed_regimen", "candidate_is_within_launched_age_range", "candidate_is_older_than_every_max_age",
    "candidate_has_waiting_time_regimen", "candidate_days_until_waiting_end", "candidate_has_waiting_end_date",
    "candidate_is_given", "candidate_is_real_slot",
)
SHARD_ROWS = 100_000
LONG_NAMES = ("row_index", "first_row_of_spell", "previous_spell_row")


def save_shards(folder: Path, arrays: dict, manifest: dict, vocab: dict, calendar: np.ndarray,
                shard_rows: int = SHARD_ROWS) -> list[Path]:
    """Write the shard folder. Input: arrays (every name of ARRAY_NAMES, same first dimension), the manifest and the
    vocabulary (dicts), the calendar table. Output: the list of shard files. Example: 250,000 rows with 100,000
    per shard -> shard_000, shard_001, shard_002."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    missing = [n for n in ARRAY_NAMES if n not in arrays]
    if missing:
        raise ValueError(f"arrays lack {missing}")
    n = len(arrays["row_index"])
    files = []
    for k, lo in enumerate(range(0, n, shard_rows)):
        path = folder / f"shard_{k:03d}.npz"
        np.savez_compressed(path, **{name: arrays[name][lo:lo + shard_rows] for name in ARRAY_NAMES})
        files.append(path)
    manifest = {**manifest, "format": SHARD_FORMAT, "n_rows": int(n), "n_shards": len(files), "shard_rows": int(shard_rows)}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (folder / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=1))
    np.savez_compressed(folder / "calendar_daily.npz", calendar=calendar.astype(np.float32))
    return files


def load_shards(folder: Path) -> tuple[dict, dict, dict, np.ndarray]:
    """Read a shard folder. Output: (arrays, manifest, vocab, calendar). Rows keep the order of row_index."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("format") != SHARD_FORMAT:
        raise ValueError(f"shard folder {folder.name} has format {manifest.get('format')!r}, expected {SHARD_FORMAT!r}: rebuild it")
    vocab = json.loads((folder / "vocab.json").read_text())
    calendar = np.load(folder / "calendar_daily.npz")["calendar"]
    parts = [np.load(p) for p in sorted(folder.glob("shard_*.npz"))]
    arrays = {n: np.concatenate([p[n] for p in parts]) for n in ARRAY_NAMES}
    if not np.array_equal(arrays["row_index"], np.arange(len(arrays["row_index"]))):
        raise ValueError("row_index must be 0..n-1 in order")
    return arrays, manifest, vocab, calendar



def load_manifest_vocab_calendar(folder: Path) -> tuple[dict, dict, np.ndarray]:
    """Read only manifest.json, vocab.json and calendar_daily.npz of a shard folder (no arrays). Output: (manifest, vocab, calendar)."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("format") != SHARD_FORMAT:
        raise ValueError(f"shard folder {folder.name} has format {manifest.get('format')!r}, expected {SHARD_FORMAT!r}: rebuild it")
    return manifest, json.loads((folder / "vocab.json").read_text()), np.load(folder / "calendar_daily.npz")["calendar"]


def to_tensors(batch_np: dict, device: str | torch.device = "cpu") -> dict:
    """Numpy arrays of a batch -> tensors on ``device``. Small integers become int64, masks stay boolean."""
    out = {}
    for name, a in batch_np.items():
        if name in ("row_index", "first_row_of_spell", "previous_spell_row", "candidate_chunk", "anonymous_customer_key"):
            continue
        t = torch.from_numpy(np.ascontiguousarray(a))
        out[name] = (t.long() if t.dtype in (torch.int8, torch.int16, torch.int32) else t).to(device)
    return out


def gather_rows(arrays: dict, rows: np.ndarray) -> dict:
    """Copy the rows of a batch out of the full arrays (a copy, so scheduled sampling may overwrite it)."""
    return {name: arrays[name][rows].copy() for name in ARRAY_NAMES}


def make_batch(arrays: dict, rows: np.ndarray, device: str | torch.device = "cpu") -> dict:
    """Gather the rows of a batch into tensors on ``device``.

    Input: arrays (dict of numpy arrays), rows (row positions). Output: dict of tensors with the keys used by the
    model (history_*, candidate_*, sex, age_days, start_day_number, duration_days, has_visit_event, ...).
    """
    return to_tensors(gather_rows(arrays, rows), device)


def split_rows(arrays: dict) -> dict:
    """Row positions of each part: train (split_code 0, first chunk), valid (1), test (2, every chunk)."""
    s, chunk = arrays["split_code"], arrays["candidate_chunk"]
    return {"train": np.where((s == 0) & (chunk == 0))[0], "valid": np.where((s == 1) & (chunk == 0))[0],
            "test": np.where(s == 2)[0]}


def identifier_problems(folder: Path) -> list[str]:
    """What would identify a customer in a shard folder, as a list of short messages (empty = nothing found).

    Checks: every array in the shard files is one of ``ARRAY_NAMES`` and is numeric or boolean (no text, no object column);
    manifest.json and vocab.json have no key that names a customer, spell, dose, price or center; the folder holds no other
    file than the shards, the manifest, the vocabulary and the calendar. Example: a shard with an extra array called
    customer_id gives ["unexpected array customer_id in shard_000.npz"].
    """
    folder = Path(folder)
    problems = []
    allowed = {"manifest.json", "vocab.json", "calendar_daily.npz", "numeric_meta.json"}
    numeric_files = {"numeric_states.npz", "regimen_tables.npz"}
    for p in sorted(folder.rglob("*")):
        if p.is_dir() or p.name in allowed:
            continue
        if p.name in numeric_files:  # the numeric pack: only numbers
            z = np.load(p)
            problems += [f"array {n} in {p.name} is not numeric or boolean" for n in z.files if z[n].dtype.kind not in "biuf"]
            continue
        if not (p.name.startswith("shard_") and p.suffix == ".npz"):
            problems.append(f"unexpected file {p.name}")
            continue
        z = np.load(p)
        for name in z.files:
            if name not in ARRAY_NAMES:
                problems.append(f"unexpected array {name} in {p.name}")
            elif z[name].dtype.kind not in "biuf":
                problems.append(f"array {name} in {p.name} is not numeric or boolean")
    banned = ("customer_id", "spell_id", "price", "center", "dose_id", "candidate_id")

    def keys(x):
        if isinstance(x, dict):
            for k, v in x.items():
                yield str(k)
                yield from keys(v)
        elif isinstance(x, list):
            for v in x:
                yield from keys(v)

    for fixed in ("manifest.json", "vocab.json", "numeric_meta.json"):
        if (folder / fixed).exists():
            for k in keys(json.loads((folder / fixed).read_text())):
                if any(b in k.lower() for b in banned):
                    problems.append(f"key {k} in {fixed} may identify a customer")
    return problems


def forbidden_hits(folder: Path, names: list[str]) -> list[str]:
    """Names that must not appear in a shard folder: searched case-insensitively in every file name and in the text of
    manifest.json and vocab.json. ``names`` are the forbidden names given by the caller (the provider's name and every center name; the caller reads them from the project rules and the raw center table, they are never written in this code). Output: the matching names
    (as the index of the name in the list, never the name itself, so nothing is printed). Example: a vocabulary that
    lists a disease called "Flu" does not match."""
    folder = Path(folder)
    low = [n.lower() for n in names if n and str(n).strip()]
    texts = [p.name.lower() for p in folder.rglob("*")]
    for fixed in ("manifest.json", "vocab.json"):
        if (folder / fixed).exists():
            texts.append((folder / fixed).read_text().lower())
    blob = "\n".join(texts)
    return [f"name #{i}" for i, n in enumerate(low) if n in blob]


# ---------------------------------------------------------------------------------------------
# Numeric customer states for scheduled sampling on the cluster (numpy only)
# ---------------------------------------------------------------------------------------------
NUMERIC_SCALARS = ("step_day", "last_provider_day", "birth_day", "real_data_cutoff_day", "first_package_day", "first_single_day")


def pack_numeric_states(states: list, row_index: np.ndarray, n_diseases: int) -> dict:
    """Stack due_dates_numeric.NumericState objects into arrays, one array per field, first axis = state.

    Input: the states, the row_index of the shard row each state belongs to (same order), the number of diseases. Output: a dict:
    ``row_index`` [n] (int64); one int32 array per name of NUMERIC_SCALARS [n]; ``planned_dose_created_day`` [n, D] int32; the
    doses of all states one after the other (``dose_regimen`` int16, ``dose_no`` int8, ``dose_day`` int32, ``dose_course`` int32)
    with ``dose_offset`` [n + 1]; the open package rows (``package_disease`` int8, ``package_created_day`` int32, ``package_row``
    int32) with ``package_offset`` [n + 1]. The candidates are not stored: ``unpack_numeric_state`` rebuilds them with
    candidates_numeric. Example: 3 states with 2, 0 and 5 doses give dose_offset [0, 2, 2, 7].
    """
    def flat(name, dtype):
        parts = [np.asarray(getattr(s, name)) for s in states]
        return (np.concatenate(parts) if parts else np.zeros(0)).astype(dtype)

    def offsets(name):
        return np.concatenate([[0], np.cumsum([len(getattr(s, name)) for s in states])]).astype(np.int64)

    out = {"row_index": np.asarray(row_index, dtype=np.int64)}
    for name in NUMERIC_SCALARS:
        out[name] = np.array([getattr(s, name) for s in states], dtype=np.int32)
    out["planned_dose_created_day"] = (np.stack([s.planned_dose_created_day for s in states]) if states
                                       else np.zeros((0, n_diseases))).astype(np.int32)
    out.update(dose_regimen=flat("dose_regimen", np.int16), dose_no=flat("dose_no", np.int8), dose_day=flat("dose_day", np.int32),
               dose_course=flat("dose_course", np.int32), dose_offset=offsets("dose_regimen"))
    out.update(package_disease=flat("package_disease", np.int8), package_created_day=flat("package_created_day", np.int32),
               package_row=flat("package_row", np.int32), package_offset=offsets("package_disease"))
    return out


NUMERIC_RAGGED = {"dose_offset": ("dose_regimen", "dose_no", "dose_day", "dose_course"),
                  "package_offset": ("package_disease", "package_created_day", "package_row")}


def join_numeric_packs(packs: list) -> dict:
    """Join the packs of several customer groups into one pack sorted by row_index, equal to packing all states at once.

    Input: dicts of ``pack_numeric_states`` (each in any row order). Output: one dict of the same arrays: the per-state arrays
    are joined and put in row_index order, the doses and package rows follow their states, and dose_offset and package_offset are
    rebuilt. Example: packs with row_index [4, 9] and [2] give row_index [2, 4, 9]; the doses of row 2 come first.
    """
    per_state = ["row_index", *NUMERIC_SCALARS, "planned_dose_created_day"]
    out = {name: np.concatenate([q[name] for q in packs]) for name in per_state}
    order = np.argsort(out["row_index"], kind="stable")
    out = {name: values[order] for name, values in out.items()}
    for offset_name, names in NUMERIC_RAGGED.items():
        lengths = np.concatenate([np.diff(q[offset_name]) for q in packs])
        bases = np.concatenate([q[offset_name][:-1] + shift for q, shift in
                                zip(packs, np.cumsum([0] + [int(q[offset_name][-1]) for q in packs[:-1]]))])
        lengths, starts = lengths[order], bases[order]
        new_offset = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        take = np.repeat(starts - new_offset[:-1], lengths) + np.arange(new_offset[-1])
        for name in names:
            out[name] = np.concatenate([q[name] for q in packs])[take]
        out[offset_name] = new_offset
    return out


def unpack_numeric_state(pack: dict, i: int, tables):
    """The NumericState of the i-th packed state (numpy only; the candidates are rebuilt with candidates_numeric).

    Input: the dict of ``pack_numeric_states`` (or ``load_numeric_pack``), the position i, the RegimenTables. Output: a
    due_dates_numeric.NumericState equal to the one that was packed. Example: unpack_numeric_state(pack, 0, tables).
    """
    from schedpred import due_dates_numeric as dn

    d0, d1 = int(pack["dose_offset"][i]), int(pack["dose_offset"][i + 1])
    p0, p1 = int(pack["package_offset"][i]), int(pack["package_offset"][i + 1])
    sc = {name: int(pack[name][i]) for name in NUMERIC_SCALARS}
    dose_regimen, dose_no = pack["dose_regimen"][d0:d1].astype(np.int64), pack["dose_no"][d0:d1].astype(np.int64)
    dose_day, dose_course = pack["dose_day"][d0:d1].astype(np.int64), pack["dose_course"][d0:d1].astype(np.int64)
    planned = pack["planned_dose_created_day"][i].astype(np.int64)
    candidates = dn.candidates_numeric(tables, sc["birth_day"], sc["step_day"], sc["last_provider_day"], dose_regimen, dose_no,
                                       dose_day, dose_course, planned)
    return dn.NumericState(
        step_day=sc["step_day"], last_provider_day=sc["last_provider_day"], birth_day=sc["birth_day"],
        real_data_cutoff_day=sc["real_data_cutoff_day"], dose_regimen=dose_regimen, dose_no=dose_no, dose_day=dose_day,
        dose_course=dose_course, planned_dose_created_day=planned, first_package_day=sc["first_package_day"],
        first_single_day=sc["first_single_day"], package_disease=pack["package_disease"][p0:p1].astype(np.int64),
        package_created_day=pack["package_created_day"][p0:p1].astype(np.int64), package_row=pack["package_row"][p0:p1].astype(np.int64),
        candidates=candidates)


def save_numeric_pack(folder: Path, pack: dict, tables, disease_names: list, reference_day: str) -> None:
    """Write the packed states, the RegimenTables (once) and a small meta file to ``folder`` (no customer id, price or center name)."""
    from dataclasses import asdict

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "numeric_states.npz", **pack)
    np.savez_compressed(folder / "regimen_tables.npz", **{k: np.asarray(v) for k, v in asdict(tables).items()})
    (folder / "numeric_meta.json").write_text(json.dumps({"format": "survformer_numeric_v1", "disease_names": list(disease_names),
                                                          "reference_day": reference_day, "n_states": int(len(pack["row_index"]))},
                                                         ensure_ascii=False, indent=1))


def load_numeric_pack(folder: Path) -> tuple[dict, object, dict]:
    """Read what ``save_numeric_pack`` wrote. Output: (pack dict, RegimenTables, meta dict)."""
    from schedpred import due_dates_numeric as dn

    folder = Path(folder)
    pack = {k: v for k, v in np.load(folder / "numeric_states.npz").items()}
    tables = dn.RegimenTables(**{k: v for k, v in np.load(folder / "regimen_tables.npz").items()})
    return pack, tables, json.loads((folder / "numeric_meta.json").read_text())
