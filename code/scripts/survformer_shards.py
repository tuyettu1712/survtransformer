"""Build the anonymous shard folder of CQ-SurvFormer on this computer (Mac).

Reads the part 3 tables (visits, spells, candidates, vaccine_disease) and the customer table of part 2, builds the
integer arrays (src/schedpred/survformer_sequence.py) and writes two folders:
  --out-dir  the shards: arrays, manifest.json, vocab.json, calendar_daily.npz (this is the only folder that may
             be copied to the cluster);
  --map-dir  row_map.parquet, the table that maps row_index back to customer and candidate ids (stays here).
Before the shard folder is marked ready, it is searched for the forbidden words given with --forbid and every center name (case-insensitive);
a match stops the script. Example (synthetic data, all customers):
  uv run python scripts/survformer_shards.py --part3-dir ../data/synthetic/processed --out-dir /path/shards --map-dir /path/map
"""

import argparse
import json
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from schedpred import config
from schedpred import survformer_sequence as ps
from schedpred import survformer_data as sd


def read_table(path: Path) -> pd.DataFrame:
    """Read a Parquet table; the stored pandas metadata is ignored (list columns come back as arrays)."""
    return pq.read_table(path).to_pandas(ignore_metadata=True)


def center_names(raw_dir: Path) -> list[str]:
    """Center names to search for (column center_name of the raw center table); empty when the file is absent."""
    files = sorted(raw_dir.glob("tbl_trung_tam_*.parquet"))
    if not files:
        return []
    return [str(x) for x in pd.read_parquet(files[0], columns=["center_name"]).center_name.dropna().unique()]


def build_numeric_pack(a) -> None:
    """Write the numeric customer states for scheduled sampling next to an existing shard folder (Mac only).

    For every training and validation row of the shards (first chunk), the state of the customer at the start of that spell is built
    with preprocess_inputs.states_at (cut-off date = the start of the spell), converted to due_dates_numeric.NumericState with day 0 =
    the origin, and packed with survformer_data.pack_numeric_states group by group (so only one group of state objects is
    in memory at a time); the group packs are joined in row_index order by survformer_data.join_numeric_packs. The RegimenTables are saved once. The output
    folder gets the same identifier check as the shards; the time, peak memory by step and size go to numeric_meta.json.
    """
    from schedpred import due_dates as dd

    t0 = time.perf_counter()
    origin = pd.Timestamp(a.origin)
    rm = pd.read_parquet(a.map_dir / "row_map.parquet", columns=["row_index", "spell_id", "customer_id", "split_code", "candidate_chunk"])
    rm = rm[(rm.split_code < 2) & (rm.candidate_chunk == 0)]
    spells = pq.read_table(a.part3_dir / "spells.parquet", columns=["spell_id", "start_date"]).to_pandas(ignore_metadata=True)
    anchors = rm.merge(spells, on="spell_id").rename(columns={"start_date": "step_date"})[["customer_id", "step_date", "row_index"]]
    regimen = read_table(a.regimen_file or (a.part2_dir or a.part3_dir) / "regimen.parquet")
    tracker = ps.StepMemory()
    packs, n_states = [], 0
    try:
        with tracker.step("regimen_tables"):
            tables_n, names = dd.numeric_regimen_tables(regimen, origin)
        customers = np.array(sorted(anchors.customer_id.unique()))
        step = a.customers_per_group or len(customers)
        for lo in range(0, len(customers), step):
            group = customers[lo:lo + step]
            with tracker.step("read_part2_tables"):
                flt = [("customer_id", "in", list(group))]
                p2 = a.part2_dir or a.part3_dir
                tables = {"customer": pq.read_table(p2 / "customer.parquet", filters=flt).to_pandas(ignore_metadata=True),
                          "dose_history": pq.read_table(p2 / "dose_history.parquet", filters=flt).to_pandas(ignore_metadata=True),
                          "regimen": regimen}
            with tracker.step("states_and_numeric_states"):
                s_, r_ = ps.numeric_states_of_anchors(tables, anchors[anchors.customer_id.isin(set(group))], origin,
                                                      config.DATA_END, tables_n, names)
            with tracker.step("pack_group"):  # the packed arrays are small; the state objects of the group are freed at once
                packs.append(sd.pack_numeric_states(s_, np.array(r_, dtype=np.int64), len(names)))
                n_states += len(r_)
            del tables, s_, r_
        with tracker.step("pack_and_write"):
            pack = sd.join_numeric_packs(packs)
            sd.save_numeric_pack(a.numeric_dir, pack, tables_n, names, str(origin.date()))
        problems = sd.identifier_problems(a.numeric_dir)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        meta = json.loads((a.numeric_dir / "numeric_meta.json").read_text())
        meta["build"] = {"seconds": round(time.perf_counter() - t0, 1), "peak_memory_mib": tracker.peak_memory_mib(),
                         "peak_memory_mib_ru_maxrss": round(rss / 2**20 if sys.platform == "darwin" else rss / 2**10, 1),
                         "size_on_disk_mib": round(sum(p.stat().st_size for p in a.numeric_dir.rglob("*") if p.is_file()) / 2**20, 2),
                         "anchors": int(len(anchors)), "states": int(n_states), "customers_per_group": a.customers_per_group,
                         "steps": tracker.summary(), "identifier_check": "no match" if not problems else problems}
        (a.numeric_dir / "numeric_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    finally:
        tracker.close()
    if problems:
        raise SystemExit(f"the numeric folder may identify customers: {problems}; do not copy it")
    print("numeric states:", a.numeric_dir, meta["build"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part3-dir", required=True, type=Path)
    ap.add_argument("--part2-dir", type=Path, default=None, help="folder of customer.parquet (default: --part3-dir)")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--map-dir", required=True, type=Path)
    ap.add_argument("--origin", required=True, help="forecast origin, for example 2025-10-31; written to manifest.json")
    ap.add_argument("--train-start", default=str(config.TRAIN_START.date()))
    ap.add_argument("--customers", type=int, default=0, help="keep only this many randomly chosen customers (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-rows", type=int, default=sd.SHARD_ROWS)
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    ap.add_argument("--forbid", action="append", default=[], help="a forbidden word to search for (repeat); the provider's name goes here")
    ap.add_argument("--max-visits", type=int, default=24, help="history length")
    ap.add_argument("--max-candidates", type=int, default=32, help="query slots per row")
    ap.add_argument("--customers-per-group", type=int, default=None,
                    help="build one block per this many customers (default: one block; the arrays are the same either way)")
    ap.add_argument("--numeric-only", action="store_true",
                    help="write only the numeric customer states of scheduled sampling to --numeric-dir (needs --map-dir of an existing build)")
    ap.add_argument("--numeric-dir", type=Path, default=None, help="folder of the numeric pack (with --numeric-only)")
    ap.add_argument("--regimen-file", type=Path, default=None, help="regimen table with product_id (default: part 2 folder / regimen.parquet)")
    ap.add_argument("--min-free-gib", type=float, default=5.0, help="stop if the disk of --out-dir has less free space than this")
    a = ap.parse_args()
    t_start = time.perf_counter()
    if a.numeric_only:
        if a.numeric_dir is None:
            raise SystemExit("--numeric-only needs --numeric-dir")
        build_numeric_pack(a)
        return
    free = shutil.disk_usage(a.out_dir.parent if a.out_dir.parent.exists() else Path("/")).free / 2**30
    if free < a.min_free_gib:
        raise SystemExit(f"only {free:.1f} GiB free on the disk of --out-dir; at least {a.min_free_gib} GiB are needed")

    p3, p2 = a.part3_dir, a.part2_dir or a.part3_dir
    keep = None
    if a.customers:
        ids = np.array(sorted(set(pq.read_table(p3 / "spells.parquet", columns=["customer_id"]).column(0).to_pylist())))
        keep = set(np.random.default_rng(a.seed).choice(ids, size=min(a.customers, len(ids)), replace=False))
    source = ps.ParquetSource(p3, p2, keep)
    tracker = ps.StepMemory()
    try:
        data = ps.build_sequences_from_source(source, a.origin, a.train_start,
                                              ps.SequenceConfig(max_visits=a.max_visits, max_candidates=a.max_candidates, shuffle_seed=a.seed),
                                              a.customers_per_group, tracker)
        manifest = ps.manifest_of(data, a.origin, a.train_start)
        with tracker.step("write_shards"):
            sd.save_shards(a.out_dir, data.arrays, manifest, data.vocab.to_dict(), ps.build_calendar_daily(), a.shard_rows)
        with tracker.step("write_row_map"):
            a.map_dir.mkdir(parents=True, exist_ok=True)
            data.row_map.to_parquet(a.map_dir / "row_map.parquet", index=False)
        with tracker.step("checks"):
            problems = sd.identifier_problems(a.out_dir)
            hits = sd.forbidden_hits(a.out_dir, [*a.forbid, *center_names(a.raw_dir)])
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        manifest["build"] = {"seconds": round(time.perf_counter() - t_start, 1),  # for the handover to the Cluster runner
                             "peak_memory_mib": max(tracker.peak_memory_mib(), 0.0),
                             "peak_memory_mib_ru_maxrss": round(rss / 2**20 if sys.platform == "darwin" else rss / 2**10, 1),
                             "size_on_disk_mib": round(sum(p.stat().st_size for p in a.out_dir.rglob("*") if p.is_file()) / 2**20, 1),
                             "customers_per_group": a.customers_per_group, "steps": tracker.summary(),
                             "identifier_check": "no match" if not problems else problems}
    finally:
        tracker.close()
    (a.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    if problems:
        raise SystemExit(f"the shard folder may identify customers: {problems}; do not copy it")
    if hits:
        raise SystemExit(f"forbidden names found in the shard folder: {hits}; do not copy it")
    print(json.dumps(manifest["stats"], indent=1))
    print("shards:", a.out_dir, "| map (stays here):", a.map_dir / "row_map.parquet", "| forbidden-name and identifier checks: no match")
    for st_ in manifest["build"]["steps"]:
        print(f"  {st_['step']:24s} {st_['seconds']:8.1f} s  peak {st_['peak_memory_mib']:9.1f} MiB")
    print("build:", {k: v for k, v in manifest["build"].items() if k != "steps"})


if __name__ == "__main__":
    main()
