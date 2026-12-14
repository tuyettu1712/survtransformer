"""Run the cleaning of the delivery (module preprocess) on this computer.

Every date is required. Example:
  uv run python scripts/preprocess_run.py --raw ../data/raw --out ../data/processed --archive ../archive \
      --cutoff 2026-10-31 --origin 2025-10-31 --train-start 2023-11-01 --train-end 2025-10-31
"""

import argparse

import pandas as pd

from schedpred import preprocess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("raw", "out", "archive"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("cutoff", "origin", "train-start", "train-end"):
        parser.add_argument(f"--{name}", required=False, type=pd.Timestamp)
    parser.add_argument("--check-regimen-dates", default=None, help="a delivered tbl_phacdo.parquet: say whether its use dates would change the cleaned ones "
                        "(nothing is written; needs --out with the cleaned tables)")
    a = parser.parse_args()
    if a.check_regimen_dates:
        from pathlib import Path

        from schedpred import preprocess_regimen

        changed = preprocess_regimen.check_use_dates(pd.read_parquet(a.check_regimen_dates), pd.read_parquet(Path(a.out) / "regimen.parquet"),
                                                     pd.read_parquet(Path(a.out) / "dose_history.parquet", columns=["regimen_id", "source", "completed_on"]))
        print(f"{len(changed)} regimens would get another first or last use date" + ("" if len(changed) else ": no rebuild is needed for the dates"))
        print(changed.head(20).to_string(index=False))
        return
    if not all([a.cutoff, a.origin, a.train_start, a.train_end]):
        parser.error("--cutoff, --origin, --train-start and --train-end are required")
    preprocess.run_all(a.raw, a.out, a.archive, a.cutoff, a.origin, a.train_start, a.train_end)


if __name__ == "__main__":
    main()
