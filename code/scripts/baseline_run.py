"""Build the two simple baselines and write their run folders.

Command (Mac, local):
    uv run python scripts/baseline_run.py --source synthetic
    uv run python scripts/baseline_run.py --source real --sample 20000
Writes experiments/results/<date>_<source>_baseline_top_down/ and ..._bottom_up/ with predictions/ (clauses 5.2, 5.3)
and settings.json. A run never overwrites an existing results folder. The metrics are made by evaluation_run.py.

The full population does not fit in memory at once; --parts N runs the baselines on N groups of customers, one process at a time:
    uv run python scripts/baseline_run.py --source real --sample 500000 --parts 10
It runs four steps, each in its own process: the estimates of each group, the estimates put together, the predictions of each
group, and the merge into the two run folders <date>_<source>_<sample>_baseline_parts_top_down/ and ..._bottom_up/. Every step
writes its own folder inside <date>_<source>_<sample>_baseline_parts/ and marks it done only at its end, so the same command run again (with
--parts-dir <that folder> on another day) skips the steps that are done and goes on. A step that was cut off is kept, renamed
"<step>.interrupted_<time>", and run again. The result equals the run on every customer at once, up to float rounding.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from schedpred import baseline, config, evaluation

ORIGIN, TRAIN_START, DATA_END = config.FORECAST_ORIGIN, config.TRAIN_START, config.DATA_END  # replaced by --origin, --train-start, --data-end


RESULTS_DIR = config.RESEARCH_PROJECT_ROOT / "experiments" / "results"
ESTIMATE_TABLES = ("timing", "start_counts", "risk_counts", "new_counts", "first_doses", "first_visits", "held_out_candidates",
                   "held_out_spells")
COMBINED_TABLES = ("rates", "curves", "start_rates", "new_counts", "first_diseases")


def part_customer_ids(source: str, sample: int | None, part: int, parts: int) -> list:
    """The customer ids of group ``part`` (1 to ``parts``): every id of the customer table, sorted, cut into contiguous pieces.

    Example: 500,000 customers and 10 parts: part 1 holds the 50,000 smallest ids.
    """
    base, _part3, _label = evaluation.part3_folder(source, sample)
    ids = sorted(pd.read_parquet(base / "customer.parquet", columns=["customer_id"]).customer_id.astype(str).unique())
    return list(np.array_split(np.array(ids, dtype=object), parts)[part - 1])


def step_name(step: str, part: int | None) -> str:
    """Folder name of a step inside the parts folder, for example estimate_03, estimates, predict_10, merged."""
    return f"{step}_{part:02d}" if part else {"combine": "estimates", "merge": "merged"}[step]


def finish(folder: Path, final: Path, info: dict, t0: float) -> None:
    """Write done.json (with the time and the peak memory of this process) and give the step folder its final name."""
    info.update({"seconds": round(time.time() - t0, 1), "peak_resident_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    (folder / "done.json").write_text(json.dumps(info, indent=2, default=str))
    folder.rename(final)


def run_step(args, parts_dir: Path) -> None:
    """Run one step of the run in groups of customers (see the file description) and write its folder."""
    t0 = time.time()
    final = parts_dir / step_name(args.step, args.part)
    folder = final.with_name(final.name + ".tmp")
    folder.mkdir()
    if args.step in ("estimate", "predict"):
        ids = part_customer_ids(args.source, args.sample, args.part, args.parts)
        tables, label = evaluation.load_tables(args.source, args.sample, customer_ids=ids, weekly_doses=False)
        info = {"data": label, "customers_in_group": len(ids), "first_customer_id": str(ids[0]), "last_customer_id": str(ids[-1]),
                "sample_scale": float(tables.get("sample_scale", 1.0))}
        if args.step == "estimate":
            out = baseline.part_estimates(tables, ORIGIN, TRAIN_START)
            for name in ESTIMATE_TABLES:
                out[name].to_parquet(folder / f"{name}.parquet", index=False)
            info["totals"] = out["totals"]
        else:
            est = read_estimates(parts_dir / "estimates")
            out = baseline.part_predictions(tables, est, ORIGIN, DATA_END)
            baseline.write_baseline_run(folder, "bottom_up", out["prediction"], None, ORIGIN, out["days_waited"])
            out["component_1"].to_parquet(folder / "component_1.parquet", index=False)
            out["at_risk"].reset_index().to_parquet(folder / "at_risk.parquet", index=False)
            info["counts"] = out["counts"]
    elif args.step == "combine":
        _base, part3, _label = evaluation.part3_folder(args.source, args.sample)
        spells = pd.read_parquet(part3 / "spells.parquet", columns=["customer_id", "split", "end_date", "event", "duration_days",
                                                                     "days_before_training_start", "sample_weight"])
        groups = []
        for k in range(1, args.parts + 1):
            src = parts_dir / step_name("estimate", k)
            groups.append({name: pd.read_parquet(src / f"{name}.parquet") for name in ESTIMATE_TABLES}
                          | {"totals": json.loads((src / "done.json").read_text())["totals"]})
        est = baseline.combine_estimates(groups, spells, ORIGIN)
        for name in COMBINED_TABLES:
            est[name].to_parquet(folder / f"{name}.parquet", index=False)
        np.save(folder / "fallback_hazard.npy", est["fallback_hazard"])
        (folder / "thresholds.json").write_text(json.dumps(est["thresholds"], indent=1))
        est["threshold_table"].to_csv(folder / "threshold_table.csv", index=False)
        info = {"totals": est["totals"]}
    else:
        info = merge_parts(args, parts_dir, folder)
    finish(folder, final, info, t0)
    print(f"{final.name}: {info.get('seconds')} s, peak {info.get('peak_resident_bytes', 0) / 1e9:.1f} GB")


def read_estimates(folder: Path) -> dict:
    """The estimates written by the combine step."""
    est = {name: pd.read_parquet(folder / f"{name}.parquet") for name in COMBINED_TABLES}
    est["fallback_hazard"] = np.load(folder / "fallback_hazard.npy")
    est["totals"] = json.loads((folder / "done.json").read_text())["totals"]
    return est


def merge_parts(args, parts_dir: Path, folder: Path) -> dict:
    """The merge step: the two run folders, built in ``folder`` and moved to experiments/results/ at the end."""
    import pyarrow.parquet as pq

    from schedpred import preprocess_baseline as pb

    base, part3, label = evaluation.part3_folder(args.source, args.sample)
    est = read_estimates(parts_dir / "estimates")
    predict = [parts_dir / step_name("predict", k) for k in range(1, args.parts + 1)]
    scale = json.loads((parts_dir / step_name("estimate", 1) / "done.json").read_text())["sample_scale"]
    out = {name: folder / f"{parts_dir.name}_{name}" for name in ("top_down", "bottom_up")}
    for name in ("next_visit", "dose_probs"):  # stacked one group at a time, so the hazards of every customer are never in memory at once
        target = out["bottom_up"] / "predictions" / f"{name}.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        writer = None
        for src in predict:
            table = pq.read_table(src / "predictions" / f"{name}.parquet")
            writer = writer or pq.ParquetWriter(target, table.schema)
            writer.write_table(table.cast(writer.schema))
        writer.close()
    weeks = baseline.forecast_weeks(ORIGIN, DATA_END)
    demand = baseline.combine_demand([pd.read_parquet(p / "component_1.parquet") for p in predict],
                                     [pd.read_parquet(p / "at_risk.parquet").set_index("age_bin").sample_weight for p in predict],
                                     est, evaluation.read_table(base, "regimen"), weeks, scale)
    baseline.write_baseline_run(out["bottom_up"], "bottom_up", None, demand, ORIGIN)
    (out["bottom_up"] / "thresholds.json").write_text((parts_dir / "estimates" / "thresholds.json").read_text())
    (out["bottom_up"] / "threshold_table.csv").write_text((parts_dir / "estimates" / "threshold_table.csv").read_text())
    weekly = evaluation.read_table(base, "weekly_doses")
    vd = evaluation.read_table(base, "vaccine_disease") if (base / "vaccine_disease.parquet").exists() else evaluation.read_table(part3, "vaccine_disease")
    top_down, skipped = baseline.top_down_weeks(weekly, evaluation.read_table(base, "calendar_week"), vd, weeks, ORIGIN)
    baseline.write_baseline_run(out["top_down"], "top_down", None, top_down.rename(columns={"forecast": "doses"}), ORIGIN)
    _, unmapped = pb.doses_by_disease(weekly, vd)
    group_counts = [json.loads((p / "done.json").read_text())["counts"] for p in predict]
    counts = {key: sum(c[key] for c in group_counts) for key in group_counts[0]}
    counts.update({"sample_scale": scale, "n_weeks_without_top_down_reference": len(skipped),
                   "n_doses_empty_vaccine_id": unmapped["n_empty_vaccine_id"], "n_doses_unknown_vaccine_id": unmapped["n_unknown_vaccine_id"],
                   "share_weekly_doses_left_out": unmapped["share_left_out"], **est["totals"]})
    for name, run in out.items():
        settings = {"model": name, "data": label, "origin": str(ORIGIN.date()), "train_start": str(TRAIN_START.date()),
                    "data_end": str(DATA_END.date()), "seed": config.SEED, "counts": {k: float(v) for k, v in counts.items()},
                    "customer_groups": args.parts, "groups_folder": str(parts_dir)}
        (run / "settings.json").write_text(json.dumps(settings, indent=2))
    finals = {}
    for name, run in out.items():
        finals[name] = RESULTS_DIR / run.name
        if finals[name].exists():
            raise FileExistsError(f"{finals[name]} exists; results are never overwritten")
    for name, run in out.items():
        run.rename(finals[name])
        print(f"{name}: {finals[name]}")
    print("counts:", counts)
    return {"run_folders": {k: str(v) for k, v in finals.items()}, "counts": counts}


def run_in_groups(args) -> None:
    """Run every step that is not done yet, each in its own process, one after the other (see the file description)."""
    sample = f"_{args.sample}" if args.sample else ""
    parts_dir = Path(args.parts_dir) if args.parts_dir else RESULTS_DIR / f"{pd.Timestamp.now():%Y-%m-%d}_{args.source}{sample}_baseline_parts"
    plan = {"source": args.source, "sample": args.sample, "parts": args.parts, "origin": str(ORIGIN.date()),
            "train_start": str(TRAIN_START.date()), "data_end": str(DATA_END.date())}
    if parts_dir.exists():
        before = json.loads((parts_dir / "plan.json").read_text())
        if before != plan:
            raise SystemExit(f"{parts_dir} was made for {before}, not {plan}")
        print(f"going on with {parts_dir}")
    else:
        parts_dir.mkdir(parents=True)
        (parts_dir / "plan.json").write_text(json.dumps(plan, indent=2))
    steps = [("estimate", k) for k in range(1, args.parts + 1)] + [("combine", None)]
    steps += [("predict", k) for k in range(1, args.parts + 1)] + [("merge", None)]
    for step, part in steps:
        final = parts_dir / step_name(step, part)
        if (final / "done.json").exists():
            continue
        cut = final.with_name(final.name + ".tmp")
        if cut.exists():  # a step that was cut off: kept, under another name, and run again
            cut.rename(final.with_name(f"{final.name}.interrupted_{pd.Timestamp.now():%Y%m%d_%H%M%S}"))
        command = [sys.executable, "-u", __file__, "--source", args.source, "--parts", str(args.parts), "--parts-dir", str(parts_dir),
                   "--step", step, "--origin", str(ORIGIN.date()), "--train-start", str(TRAIN_START.date()), "--data-end", str(DATA_END.date())]
        command += (["--sample", str(args.sample)] if args.sample else []) + (["--part", str(part)] if part else [])
        if subprocess.run(command).returncode != 0:
            raise SystemExit(f"step {final.name} failed; run the same command again to go on from it")
    merged = json.loads((parts_dir / "merged" / "done.json").read_text())
    for name, run in merged["run_folders"].items():
        print(f"{name}: {run}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["synthetic", "real"], required=True)
    parser.add_argument("--sample", type=int, default=None,
                        help="size of the real part 3 sample folder, for example 20000; 500000 reads the full population")
    parser.add_argument("--parts", type=int, default=None, help="run the baselines on this many groups of customers, one at a time")
    parser.add_argument("--parts-dir", default=None, help="the folder of a run in groups, to go on with it")
    parser.add_argument("--step", choices=["estimate", "combine", "predict", "merge"], default=None, help=argparse.SUPPRESS)
    parser.add_argument("--part", type=int, default=None, help=argparse.SUPPRESS)
    for name in ("origin", "train-start", "data-end"):
        parser.add_argument(f"--{name}", type=pd.Timestamp, default=None, help=f"override the {name.replace('-', ' ')} of config.py (clause 1.2)")
    args = parser.parse_args()
    global ORIGIN, TRAIN_START, DATA_END
    ORIGIN, TRAIN_START, DATA_END = (args.origin or ORIGIN, args.train_start or TRAIN_START, args.data_end or DATA_END)
    if args.step:
        run_step(args, Path(args.parts_dir))
        return
    if args.parts:
        run_in_groups(args)
        return
    tables, label = evaluation.load_tables(args.source, args.sample)
    prefix = f"{pd.Timestamp.now():%Y-%m-%d}_{args.source}"  # the date the run starts
    out = baseline.run_baselines(tables, RESULTS_DIR, ORIGIN, TRAIN_START, DATA_END, prefix)
    for name, folder in out["run_dirs"].items():
        settings = {"model": name, "data": label, "origin": str(ORIGIN.date()), "train_start": str(TRAIN_START.date()),
                    "data_end": str(DATA_END.date()), "seed": config.SEED, "counts": {k: float(v) for k, v in out["counts"].items()}}
        (folder / "settings.json").write_text(json.dumps(settings, indent=2))
        print(f"{name}: {folder}")
    print("counts:", out["counts"])
    if len(out["skipped_weeks"]):
        print(f"top-down: {len(out['skipped_weeks'])} weeks without a reference week were skipped")


if __name__ == "__main__":
    main()
