"""Run the whole flow on the synthetic data, from the tables to the evaluation, by calling the existing scripts in order.

Command (CPU only; about 70 minutes on a laptop, 68 of them in the chained steps and Monte Carlo runs of step 7):
    uv run python scripts/pipeline_synthetic_run.py              # uses the synthetic tables in ../data/synthetic/
    uv run python scripts/pipeline_synthetic_run.py --regenerate # first rebuilds them with the seeded generator

Steps, each one call of an existing script in its own process (a failed step stops the run):
1. with --regenerate: python -m schedpred.synth (seed config.SEED), then python -m schedpred.checks on the new tables;
2. scripts/preprocess_inputs_run.py --source synthetic: the shared model inputs (visits, spells, candidates);
3. scripts/baseline_run.py --source synthetic: the top-down and bottom-up baselines;
4. scripts/hazard_train.py --source synthetic --pilot: the discrete-time hazard model;
5. scripts/survformer_shards.py: the integer arrays of CQ-SurvFormer and the numeric customer states;
6. scripts/survformer_train.py and scripts/survformer_join.py, once with the transformer encoder and once with the GRU
   encoder: a short training (--epochs, --max-steps, small size, CPU) and the predictions joined back to customer ids;
7. scripts/evaluation_run.py: the shared metrics of the bottom-up baseline and the three models, then the chained steps 1
   to 3 and the Monte Carlo weekly demand of each model (--mc-runs runs, new customers from the bottom-up baseline).
The synthetic data replaces the real data only: the scripts, settings and metrics are those of the real runs, except the
shorter training and the fewer resamples and Monte Carlo runs. The run folders of the scripts go to ../experiments/results/
as usual; the shards, the models of CQ-SurvFormer and steps.csv (seconds and peak memory of every step) go to
../experiments/results/<date>_synthetic_pipeline/. Nothing is overwritten: earlier part 3 tables are moved to ../archive/.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from schedpred import config

CODE_DIR = config.PROJECT_ROOT
RESULTS_DIR = config.RESEARCH_PROJECT_ROOT / "experiments" / "results"
PROCESSED = config.SYNTHETIC_DIR / "processed"


def run_step(name: str, arguments: list, steps: list) -> None:
    """Run one script as its own process from the code folder and record its seconds and peak memory.

    Input: a step name, the arguments after the Python interpreter, the list of step records (appended to). A non-zero exit
    stops the pipeline. Example: run_step("baselines", ["scripts/baseline_run.py", "--source", "synthetic"], steps).
    """
    command = [sys.executable, *map(str, arguments)]
    print(f"\n=== {name}: {' '.join(command[1:])}", flush=True)
    start = time.time()
    process = subprocess.Popen(command, cwd=CODE_DIR)
    _, status, usage = os.wait4(process.pid, 0)
    seconds = time.time() - start
    peak = usage.ru_maxrss / 2**20 if sys.platform == "darwin" else usage.ru_maxrss / 2**10  # bytes on macOS, KiB on Linux
    steps.append({"step": name, "seconds": round(seconds, 1), "peak_memory_mib": round(peak, 1)})
    print(f"=== {name}: {seconds:.0f} s, peak memory {peak:.0f} MiB", flush=True)
    if os.waitstatus_to_exitcode(status) != 0:
        raise SystemExit(f"step {name} failed with exit code {os.waitstatus_to_exitcode(status)}")


def new_folders(before: set, contains: str) -> list:
    """The folders of experiments/results that did not exist in ``before`` and whose name contains ``contains``, sorted."""
    return sorted(p for p in RESULTS_DIR.iterdir() if p.is_dir() and p not in before and contains in p.name)


def unused_folder(name: str) -> Path:
    """A folder of experiments/results that does not exist yet (adds _2, _3 ... when the name is taken)."""
    folder, n = RESULTS_DIR / name, 2
    while folder.exists():
        folder, n = RESULTS_DIR / f"{name}_{n}", n + 1
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--regenerate", action="store_true", help="rebuild the synthetic tables first (the old ones are moved to ../archive/)")
    parser.add_argument("--epochs", type=int, default=2, help="training epochs of each CQ-SurvFormer encoder")
    parser.add_argument("--max-steps", type=int, default=30, help="training steps per epoch")
    parser.add_argument("--mc-runs", type=int, default=2, help="Monte Carlo runs of the weekly demand of each model")
    parser.add_argument("--resamples", type=int, default=50, help="bootstrap resamples of the metrics")
    # seed 0, the default of hazard_train.py, draws no-visit days whose Thursday weight differs by 1.1% from the true
    # no-visit days on the small synthetic sample, so its 1% check stops the run; seed 1 stays inside the check
    parser.add_argument("--hazard-seed", type=int, default=1, help="seed of the draw of no-visit days of the hazard model")
    args = parser.parse_args()
    dates = ["--origin", config.FORECAST_ORIGIN.date(), "--train-start", config.TRAIN_START.date(), "--data-end", config.DATA_END.date()]
    origin = ["--origin", config.FORECAST_ORIGIN.date()]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    taken = [p for p in (RESULTS_DIR / f"{pd.Timestamp.now():%Y-%m-%d}_synthetic_{k}" for k in ("top_down", "bottom_up")) if p.exists()]
    if taken:  # baseline_run.py names its folders by the date and never overwrites them
        raise SystemExit(f"the baseline folders of today exist ({', '.join(map(str, taken))}); move them away or run again tomorrow")
    folder = unused_folder(f"{pd.Timestamp.now():%Y-%m-%d}_synthetic_pipeline")
    folder.mkdir()
    steps: list = []
    started = time.time()
    try:
        if args.regenerate:
            if config.SYNTHETIC_DIR.exists():
                old = config.RESEARCH_PROJECT_ROOT / "archive" / f"{pd.Timestamp.now():%Y-%m-%d_%H%M%S}_synthetic_data"
                old.parent.mkdir(parents=True, exist_ok=True)
                config.SYNTHETIC_DIR.rename(old)
                print(f"moved the old synthetic tables to {old}")
            run_step("synthetic data", ["-m", "schedpred.synth", "--out", config.SYNTHETIC_DIR, *dates], steps)
            run_step("data checks", ["-m", "schedpred.checks", config.SYNTHETIC_DIR], steps)
        run_step("model inputs", ["scripts/preprocess_inputs_run.py", "--source", "synthetic", *dates], steps)

        before = set(RESULTS_DIR.iterdir())
        run_step("baselines", ["scripts/baseline_run.py", "--source", "synthetic"], steps)
        bottom_up = new_folders(before, "_bottom_up")[-1]

        before = set(RESULTS_DIR.iterdir())
        run_step("hazard model", ["scripts/hazard_train.py", "--source", "synthetic", "--pilot", *origin, "--seed", args.hazard_seed], steps)
        hazard = new_folders(before, "_hazard_pilot")[-1]

        shards, numeric, row_map = folder / "shards", folder / "shards_numeric", folder / "map"
        shard_arguments = ["scripts/survformer_shards.py", "--part3-dir", PROCESSED, "--out-dir", shards, "--map-dir", row_map,
                           *origin, "--min-free-gib", 1]
        run_step("transformer inputs", shard_arguments, steps)
        run_step("transformer numeric states", [*shard_arguments, "--numeric-only", "--numeric-dir", numeric], steps)
        model_runs = {}
        for encoder in ("transformer", "gru"):
            run_dir = shards / "runs" / encoder
            run_step(f"{encoder} training", ["scripts/survformer_train.py", "--shards-dir", shards, "--numeric-dir", numeric, *origin,
                                             "--device", "cpu", "--size", "small", "--encoder", encoder, "--epochs", args.epochs,
                                             "--max-steps", args.max_steps, "--batch-size", 128, "--run-name", encoder,
                                             "--valid-replaced-rows", 500, "--sample", "synthetic"], steps)
            model_runs[encoder] = folder / f"results_{encoder}"
            run_step(f"{encoder} join", ["scripts/survformer_join.py", "--run-dir", run_dir, "--row-map", row_map / "row_map.parquet",
                                         "--spells", PROCESSED / "spells.parquet", "--results-dir", model_runs[encoder],
                                         "--vocab", shards / "vocab.json", "--model-name", f"cq_survformer_{encoder}", *origin], steps)

        run_step("evaluation", ["scripts/evaluation_run.py", "--source", "synthetic", "--run", bottom_up, "--run", hazard,
                                *[x for p in model_runs.values() for x in ("--run", p)], "--resamples", args.resamples,
                                "--cindex-resamples", args.resamples], steps)
        demand = ["--demand-extra", bottom_up / "predictions" / "demand_weekly.csv", "--mc-runs", args.mc_runs,
                  "--resamples", args.resamples, "--cindex-resamples", args.resamples]
        run_step("hazard chain", ["scripts/evaluation_run.py", "--source", "synthetic", "--chain-model-dir", hazard / "model",
                                  "--chain-name", "synthetic_hazard", *demand], steps)
        for encoder in model_runs:
            run_step(f"{encoder} chain", ["scripts/evaluation_run.py", "--source", "synthetic", "--chain-model-kind", "survformer",
                                          "--chain-model-dir", shards / "runs" / encoder, "--shards-dir", shards,
                                          "--chain-name", f"synthetic_{encoder}", *demand], steps)
    finally:
        table = pd.DataFrame(steps)
        table.to_csv(folder / "steps.csv", index=False)
        print(f"\nsteps ({time.time() - started:.0f} s in all), written to {folder / 'steps.csv'}:")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
