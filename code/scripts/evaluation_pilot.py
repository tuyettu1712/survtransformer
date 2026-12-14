"""Run the whole evaluation flow in order and write one results table.

Command (Mac, local):
    uv run python scripts/evaluation_pilot.py --source synthetic
    uv run python scripts/evaluation_pilot.py --source real --sample 20000 --model-run experiments/results/<hazard_run>
Steps, each skipped with a clear message when its input is missing:
1. read the part 2 and part 3 tables (stops here if they are missing);
2. build the two baselines (baseline.run_baselines) into new run folders;
3. evaluate the bottom-up baseline and every --model-run (a folder with predictions/) on the truth;
4. weekly demand: WAPE of the top-down and bottom-up baselines for 3, 6, 9 and 12 months;
5. write results_table.csv, settings.json and the counts into experiments/results/<date>_<source>_pilot_table/.
Models trained by their own scripts (hazard, CQ-SurvFormer) are evaluated from their prediction files; their Monte Carlo demand needs their predict_next and is
run by their own script with evaluation_chain.monte_carlo_chains. Nothing is overwritten.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from schedpred import baseline, config, evaluation, evaluation_truth
from schedpred import preprocess_baseline as pb

ORIGIN, TRAIN_START, DATA_END = config.FORECAST_ORIGIN, config.TRAIN_START, config.DATA_END  # replaced by --origin, --train-start, --data-end


RESULTS_DIR = config.RESEARCH_PROJECT_ROOT / "experiments" / "results"
TODAY = "2026-12-01"


def git_commit() -> str:
    """Short hash of the current commit of the code repository, or 'unknown' (written into the settings of every run)."""
    import subprocess

    try:
        return subprocess.run(["git", "-C", str(config.PROJECT_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def say(step: str, message: str) -> None:
    print(f"[{step}] {message}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["synthetic", "real"], required=True)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--resamples", type=int, default=200, help="bootstrap resamples (1000 for the main run)")
    parser.add_argument("--model-run", action="append", default=[], help="a run folder with predictions/ of another model")
    for name in ("origin", "train-start", "data-end"):
        parser.add_argument(f"--{name}", type=pd.Timestamp, default=None, help=f"override the {name.replace('-', ' ')} of config.py (clause 1.2)")
    args = parser.parse_args()
    global ORIGIN, TRAIN_START, DATA_END
    ORIGIN, TRAIN_START, DATA_END = (args.origin or ORIGIN, args.train_start or TRAIN_START, args.data_end or DATA_END)

    try:
        tables, label = evaluation.load_tables(args.source, args.sample)
    except FileNotFoundError as err:
        say("1 read tables", f"STOP: {err}")
        return
    say("1 read tables", f"read {label}: {len(tables['spells'])} spells")
    folder = RESULTS_DIR / f"{TODAY}_{args.source}_pilot_table"
    n = 2
    while folder.exists() or (RESULTS_DIR / f"{folder.name.replace('_pilot_table', '_pilot')}_bottom_up").exists():
        folder = RESULTS_DIR / f"{TODAY}_{args.source}_pilot_table_{n}"  # a name is taken when the table folder or its baseline folders exist
        n += 1
    out = baseline.run_baselines(tables, RESULTS_DIR, ORIGIN, TRAIN_START, DATA_END,
                                 folder.name.replace("_pilot_table", "_pilot"))
    say("2 baselines", f"written {', '.join(str(p) for p in out['run_dirs'].values())}; counts {out['counts']}")
    truth = evaluation_truth.build_truth(tables["spells"], tables["visits"], tables["customer"], tables["candidates"],
                                         ORIGIN, DATA_END)
    rows = []
    preds_by_model, thresholds_by_model = {}, {}
    runs = {"bottom_up": out["run_dirs"]["bottom_up"], **{Path(p).name: Path(p) for p in args.model_run}}
    for name, run in runs.items():
        if not (Path(run) / "predictions" / "next_visit.parquet").exists():
            say("3 evaluate", f"SKIP {name}: no predictions/next_visit.parquet in {run}")
            continue
        thr_file = next((f for f in (Path(run) / "thresholds.json", Path(run) / "model" / "thresholds.json") if f.exists()), None)
        if thr_file is None:
            say("3 evaluate", f"SKIP {name}: no thresholds.json in {run} (every model brings the thresholds it chose on its held-out set of the training period)")
            continue
        thresholds = json.loads(thr_file.read_text())
        pred = evaluation.read_prediction(run)
        mdir = folder / name  # metrics go into the table folder (<table>/<model>/metrics/), never into another model's run folder
        res = evaluation.evaluate_run(mdir, pred, truth, thresholds, args.resamples)
        preds_by_model[name], thresholds_by_model[name] = pred, thresholds
        thr = float(thresholds["all"])  # the common threshold
        given = evaluation_truth.given_candidates_step1(tables["dose_history"], tables["candidates"], tables["spells"], truth, ORIGIN)
        doses = evaluation_truth.true_doses_step1(tables["dose_history"], truth, ORIGIN)
        cand = evaluation.evaluate_candidate_level(pred, tables["candidates"], tables["spells"], given, doses, thr)
        cand.to_csv(mdir / "metrics" / "candidate_level.csv", index=False)
        evaluation.missed_doses_by_age(truth, given, doses).to_csv(mdir / "metrics" / "candidate_level_by_age.csv", index=False)
        for r in res["timing"].itertuples():
            rows.append({"model": name, "metric": f"auc_{r.cutoff_days}d", "value": r.auc})
            rows.append({"model": name, "metric": f"brier_{r.cutoff_days}d", "value": r.brier})
        rows.append({"model": name, "metric": "integrated_brier", "value": res["timing"].integrated_brier.iloc[0]})
        rows.append({"model": name, "metric": "chain_step1_mae_censored", "value": res["chain_step"].mae_censored.iloc[0]})
        for col in ("micro_f1", "macro_f1", "exact_set_match"):
            rows.append({"model": name, "metric": f"dose_set_{col}", "value": res["dose_sets"][col].iloc[0]})
        rows.append({"model": name, "metric": "share_true_doses_not_candidates", "value": cand.share_true_doses_not_candidates.iloc[0]})
        rows.append({"model": name, "metric": "candidate_recall_of_all_true_doses", "value": cand.recall_of_all_true_doses.iloc[0]})
        rows.append({"model": name, "metric": "candidate_recall_listed_only", "value": cand.recall_among_candidates.iloc[0]})
        say("3 evaluate", f"{name}: AUC 365 d = {res['timing'].auc.iloc[-1]:.3f}")
    if len(preds_by_model) >= 2 and "bottom_up" in preds_by_model:
        comparison = evaluation.compare_models(preds_by_model, thresholds_by_model, truth, "bottom_up", args.resamples)
        folder.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(folder / "model_comparison.csv", index=False)
        say("3b compare", "paired bootstrap of every model against bottom_up written to model_comparison.csv")
        for r in comparison[comparison.kind.str.startswith("difference")].itertuples():
            rows.append({"model": r.model, "metric": f"{r.metric}_minus_bottom_up", "value": r.estimate})
    vd = tables.get("vaccine_disease_full", tables["vaccine_disease"])
    weeks = out["bottom_up_demand"].week_start.drop_duplicates()
    for mode, suffix in (("disease_list", ""), ("leave_out", "_rows_without_vaccine_left_out")):
        actual, info = pb.doses_by_disease(tables["weekly_doses"], vd, mode)
        say("4 demand", f"mode {mode}: {info['share_left_out']:.4%} of the weekly doses left out "
                        f"(empty vaccine_id {info['n_empty_vaccine_id']:.0f}, unknown vaccine_id {info['n_unknown_vaccine_id']:.0f})")
        totals = pb.weekly_totals_by_tet_offset(tables["weekly_doses"], tables["calendar_week"], vd, ORIGIN, mode)
        parts = []
        for wk in weeks:
            try:
                parts.append(baseline.top_down_forecast(totals, tables["calendar_week"], [wk], ORIGIN))
            except ValueError:
                pass
        top_down = pd.concat(parts, ignore_index=True).rename(columns={"forecast": "doses"}) if parts else pd.DataFrame()
        for name, fc in (("top_down", top_down), ("bottom_up", out["bottom_up_demand"][["disease", "week_start", "doses"]])):
            if fc.empty:
                say("4 demand", f"SKIP {name}: no forecast weeks")
                continue
            table = evaluation.evaluate_demand(fc[["disease", "week_start", "doses"]], actual, ORIGIN)
            for r in table.itertuples():
                rows.append({"model": name, "metric": f"wape_{r.horizon_months}m{suffix}", "value": r.wape})
            say("4 demand", f"{name} ({mode}): WAPE {', '.join(f'{r.horizon_months}m {r.wape:.3f}' for r in table.itertuples())}")
        rows.append({"model": "weekly_doses", "metric": f"share_left_out{suffix}", "value": info["share_left_out"]})
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / "results_table.csv", index=False)
    (folder / "settings.json").write_text(json.dumps({
        "commit": git_commit(), "data": label, "origin": str(ORIGIN.date()), "data_end": str(DATA_END.date()), "seed": config.SEED,
        "bootstrap_resamples": args.resamples, "model_runs": [str(p) for p in args.model_run], "thresholds_files": "thresholds.json of each run (chosen on its held-out set of the training period)", "counts": {k: float(v) for k, v in out["counts"].items()},
        "unknown_vaccine_ids_left_out": "vaccine_ids 4182, 5706 and 4168 (59 doses) are not in the vaccine_disease table",
        "vaccine_category_split": "not computed: no disease-to-category table was passed"}, indent=2))
    say("5 table", f"written {folder / 'results_table.csv'}")


if __name__ == "__main__":
    main()
