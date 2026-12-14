"""Build the shared model inputs (data contract part 3) from the cleaned tables (part 2) on this computer.

Reads customer, dose_history and regimen (<table>.parquet) from the input folder: data/synthetic/processed/
for --source synthetic, data/processed/ for --source real (written by scripts/preprocess_run.py).
Writes vaccine_disease, visits, spells and candidates (<table>.parquet) to the same folder; with
--sample-customers N they go to a subfolder part3_sample_<N>/ instead, so a sample is never mistaken for
the full table. With --chunk-customers K, candidates are written as candidates_part_<k>.parquet, each with
every spell of K customers (fixed split of the sorted customer ids). Files already there are first moved to <archive>/part3_<source>_<timestamp>/ (nothing is
overwritten). It also writes candidates_missed_summary.csv: (spell, disease) pairs given at the visits that end
spells but missing from the candidates, by split, reason and age group, and candidate_coverage.csv: the coverage and
the number of candidates per spell by kind. The regimen table gets its product and launch date once, from the whole
dose history (preprocess_inputs.regimen_catalog). Every date is required (data contract clause 1.2). Example:
  uv run python scripts/preprocess_inputs_run.py --source real --sample-customers 20000 \
      --origin 2025-10-31 --train-start 2023-11-01 --data-end 2026-10-31
The 50,000-customer sample holds the 20,000 pilot customers and 30,000 new ones:
  uv run python scripts/preprocess_inputs_run.py --source real --sample-customers 50000 --base-sample-customers 20000 \
      --origin 2025-10-31 --train-start 2023-11-01 --data-end 2026-10-31
"""

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from schedpred import config, due_dates, preprocess_inputs, schema

PART2_NEEDED = ("customer", "dose_history", "regimen")
SOURCES = {"synthetic": config.SYNTHETIC_DIR / "processed", "real": config.PROCESSED_DIR}


def sample_customers(customer: pd.DataFrame, n: int, seed: int) -> set:
    """n customer_ids drawn at random without replacement (seeded). Example: sample_customers(c, 100, 6140)."""
    ids = np.sort(customer.customer_id.unique())
    rng = np.random.default_rng(seed)
    return set(rng.choice(ids, size=min(n, len(ids)), replace=False))


def extended_sample(customer: pd.DataFrame, n: int, base: int, seed: int) -> set:
    """n customer_ids that contain the ``base`` customers of sample_customers(customer, base, seed), plus n - base more
    drawn at random (seeded with seed + 1) from the other customers. Example: extended_sample(c, 50_000, 20_000, 6140)
    holds the 20,000 pilot customers and 30,000 new ones."""
    first = sample_customers(customer, base, seed)
    rest = customer[~customer.customer_id.isin(first)]
    return first | sample_customers(rest, n - base, seed + 1)


def archive_existing(out_dir: Path, archive_dir: Path, source: str) -> Path | None:
    """Move the part 3 files already in out_dir to a dated folder of archive_dir; return that folder."""
    old = [out_dir / f"{name}.parquet" for name in preprocess_inputs.PART3_COLUMNS
           if (out_dir / f"{name}.parquet").exists()]
    old += sorted(out_dir.glob("candidates_part_*.parquet"))
    old += [p for p in (out_dir / "candidates_missed_summary.csv", out_dir / "candidate_coverage.csv") if p.exists()]
    if not old:
        return None
    dest = archive_dir / f"part3_{source}_{pd.Timestamp.now():%Y-%m-%d_%H%M%S}"
    dest.mkdir(parents=True, exist_ok=False)
    for path in old:
        shutil.move(str(path), dest / path.name)
    return dest


def customer_chunks(customer_ids, k: int) -> list[np.ndarray]:
    """Fixed split of the sorted customer ids into parts of k customers (the same on every run).
    Example: ids K1..K5, k=2 -> [K1, K2], [K3, K4], [K5]."""
    ids = np.sort(pd.unique(pd.Series(customer_ids)))
    return [ids[i:i + k] for i in range(0, len(ids), k)]


def add_up_coverage(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Add the candidate_coverage tables of several customer chunks: counts are summed, the averages per spell are
    weighted by the number of spells, coverage is recomputed. Example: two chunks with 100 and 300 spells."""
    allp = pd.concat([p.assign(chunk=i) for i, p in enumerate(parts)], ignore_index=True)
    wide = allp.pivot_table(index=["chunk", "split"], columns="measure", values="value").reset_index()
    out = []
    for split, g in wide.groupby("split"):
        n = g.spells.sum()
        out += [(split, "spells", n), (split, "true_pairs", g.true_pairs.sum()),
                (split, "pairs_in_candidates", g.pairs_in_candidates.sum()),
                (split, "coverage", g.pairs_in_candidates.sum() / max(g.true_pairs.sum(), 1))]
        for col in g.columns:
            if col.startswith(("candidates_per_spell", "open_planned_dose_per_spell")):
                out.append((split, col, float((g[col] * g.spells).sum() / n)))
        if "share_given_at_next_visit" in g and g.share_given_at_next_visit.notna().any():
            out.append((split, "share_given_at_next_visit", float(g.share_given_at_next_visit.mean())))
    return pd.DataFrame(out, columns=["split", "measure", "value"])


def run_in_chunks(tables: dict, a, out_dir: Path, t0: float) -> None:
    """vaccine_disease, visits and spells in one file each; candidates in parts that each hold every spell
    of their customers, so no spell is split across files."""
    dh = tables["dose_history"]
    v = preprocess_inputs.visits(dh, a.origin, a.data_end)
    sp = preprocess_inputs.spells(v, tables["customer"], a.origin, a.train_start, a.data_end)
    whole = {"vaccine_disease": preprocess_inputs.vaccine_disease(dh, a.data_end), "visits": v, "spells": sp}
    out_dir.mkdir(parents=True, exist_ok=True)
    moved = archive_existing(out_dir, a.archive, a.source)
    if moved:
        print(f"moved the previous part 3 files to {moved}")
    for name, df in whole.items():
        print(f"{name}: {len(df):,} rows; contract problems: "
              f"{schema.validate_frame(df, schema.PART3_TABLES[name]) or 'none'}")
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    dh_by = dh.set_index("customer_id")
    missed, n_given, n_rows, coverage = [], 0, 0, []
    for k, ids in enumerate(customer_chunks(sp.customer_id, a.chunk_customers)):
        keep = set(ids)
        s_k = sp[sp.customer_id.isin(keep)]
        d_k = dh_by.loc[dh_by.index.intersection(ids)].reset_index()
        c_k = tables["customer"][tables["customer"].customer_id.isin(keep)]
        cand = preprocess_inputs.spell_candidates(s_k, d_k, tables["regimen"], c_k, a.origin, a.c_horizon_days)
        problems = schema.validate_frame(cand, schema.CANDIDATES)
        cand.to_parquet(out_dir / f"candidates_part_{k:03d}.parquet", index=False)
        missed.append(preprocess_inputs.missed_doses(s_k, cand, d_k, tables["regimen"], c_k, a.c_horizon_days))
        n_given += preprocess_inputs.given_at_train_ends(s_k, d_k)
        coverage.append(preprocess_inputs.candidate_coverage(s_k, cand, d_k))
        n_rows += len(cand)
        print(f"candidates part {k:03d}: {len(ids):,} customers, {len(cand):,} rows, contract problems: "
              f"{problems or 'none'} ({time.time() - t0:.0f} s)")
    m = pd.concat(missed, ignore_index=True)
    preprocess_inputs.missed_summary(m, n_given).to_csv(out_dir / "candidates_missed_summary.csv", index=False)
    add_up_coverage(coverage).to_csv(out_dir / "candidate_coverage.csv", index=False)
    print(f"candidates: {n_rows:,} rows in total; (spell, disease) pairs given at the visits that end spells: "
          f"{n_given:,}; not among the candidates: {len(m):,} ({len(m) / max(n_given, 1):.1%})")
    print(f"done in {time.time() - t0:.0f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, choices=sorted(SOURCES))
    parser.add_argument("--sample-customers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--base-sample-customers", type=int, default=None,
                        help="with --sample-customers N: the sample also holds the customers of the sample of this size "
                             "(same seed), for example 20000 for the pilot customers; the others are drawn at random")
    parser.add_argument("--c-horizon-days", type=int, default=due_dates.C_HORIZON_DAYS,
                        help="type c also covers regimens the customer becomes old enough for within this many days")
    parser.add_argument("--chunk-customers", type=int, default=None,
                        help="write candidates as candidates_part_<k>.parquet, k customers per part (sorted ids)")
    parser.add_argument("--archive", type=Path, default=config.RESEARCH_PROJECT_ROOT / "archive")
    for name in ("origin", "train-start", "data-end"):
        parser.add_argument(f"--{name}", required=True, type=pd.Timestamp)
    a = parser.parse_args()

    in_dir = SOURCES[a.source]
    t0 = time.time()
    tables = {name: pd.read_parquet(in_dir / f"{name}.parquet") for name in PART2_NEEDED}
    print(f"read part 2 from {in_dir}: " + ", ".join(f"{k} {len(v):,} rows" for k, v in tables.items()))
    had_catalog = {"product_id", "launch_date"} <= set(tables["regimen"].columns) and tables["regimen"].product_id.notna().any()
    tables["regimen"] = preprocess_inputs.regimen_catalog(tables["regimen"], tables["dose_history"])  # the whole history
    if not had_catalog:  # keep the catalogued regimen table next to the cleaned tables, so no caller computes it again
        old_path = in_dir / "regimen.parquet"
        stamp = time.strftime("%Y%m%d_%H%M%S")
        saved = a.archive / f"regimen_before_catalog_{stamp}"
        saved.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old_path, saved / "regimen.parquet")
        tables["regimen"].to_parquet(old_path, index=False)
        print(f"wrote the catalogued regimen table (product_id, launch_date) to {old_path}; old copy in {saved}")
    out_dir = in_dir
    if a.sample_customers:
        keep = (extended_sample(tables["customer"], a.sample_customers, a.base_sample_customers, a.seed)
                if a.base_sample_customers else sample_customers(tables["customer"], a.sample_customers, a.seed))
        tables["customer"] = tables["customer"][tables["customer"].customer_id.isin(keep)]
        tables["dose_history"] = tables["dose_history"][tables["dose_history"].customer_id.isin(keep)]
        out_dir = in_dir / f"part3_sample_{a.sample_customers}"
        print(f"sample of {len(keep):,} customers (seed {a.seed}): {len(tables['dose_history']):,} doses")
    if a.chunk_customers:
        run_in_chunks(tables, a, out_dir, t0)
        return
    out = preprocess_inputs.build_all(tables, a.origin, a.train_start, a.data_end, c_horizon_days=a.c_horizon_days)
    for name, df in out.items():
        table = schema.PART3_TABLES[name]
        pending = [c for c in preprocess_inputs.PENDING_IN_SCHEMA.get(name, ()) if c not in table.column_names]
        problems = schema.validate_frame(df.drop(columns=pending), table)
        print(f"{name}: {len(df):,} rows; contract problems: {problems or 'none'}")
    out_dir.mkdir(parents=True, exist_ok=True)
    moved = archive_existing(out_dir, a.archive, a.source)
    if moved:
        print(f"moved the previous part 3 files to {moved}")
    for name, df in out.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    missed = preprocess_inputs.missed_doses(out["spells"], out["candidates"], tables["dose_history"],
                                            tables["regimen"], tables["customer"], a.c_horizon_days)
    n_given = preprocess_inputs.given_at_train_ends(out["spells"], tables["dose_history"])
    summary = preprocess_inputs.missed_summary(missed, n_given)
    summary.to_csv(out_dir / "candidates_missed_summary.csv", index=False)
    coverage = preprocess_inputs.candidate_coverage(out["spells"], out["candidates"], tables["dose_history"])
    coverage.to_csv(out_dir / "candidate_coverage.csv", index=False)
    print(f"(spell, disease) pairs given at the visits that end spells: {n_given:,}; not among the candidates: "
          f"{len(missed):,} ({len(missed) / max(n_given, 1):.1%})")
    print(missed.groupby(["split", "reason"]).size().rename("pairs").to_string())
    print(coverage.to_string())
    sp = out["spells"]
    print(sp.groupby("split").agg(spells=("spell_id", "size"), customers=("customer_id", "nunique"),
                                  event_share=("event", "mean")).to_string())
    print(f"wrote {len(out)} files to {out_dir} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
