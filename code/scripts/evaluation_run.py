"""Evaluate prediction files with the shared metrics.

Command (Mac, local):
    uv run python scripts/evaluation_run.py --source synthetic --run experiments/results/<run_folder> [--run ...]
    uv run python scripts/evaluation_run.py --source real --sample 20000 --run <folder> --resamples 1000
Each run folder must hold predictions/next_visit.parquet and predictions/dose_probs.parquet (clauses 5.2, 5.3). The
truth is built from the same tables (origin 2025-10-31, last observed day 2026-10-31). Writes <run_folder>/metrics/*.csv.
Chain mode (chain steps 1 to 3 and weekly demand by Monte Carlo), instead of --run:
    uv run python scripts/evaluation_run.py --source real --sample 20000 --chain-model-dir experiments/results/<hazard_run>/model \\
        --chain-name hazard_pilot_9 \\
        --demand-extra <bottom-up run>/predictions/demand_weekly.csv --mc-runs 20 --mc-customers 500
It builds the customer states at the origin, calls the model's predict_next (HazardModel, or CQ-SurvFormer with --chain-model-kind
survformer --shards-dir <shard folder>) and due_dates.update_candidates, writes
experiments/results/<date>_<source>_chain_<name>/ with the median path (chain steps 1 to 3: errors and dose sets) and the
Monte Carlo chains and weekly demand (K runs, the WAPE and its standard error). A new folder each time, never overwritten.
The median path of many customers can be cut into N parts run by separate processes, then merged; the median path uses no random
numbers, so the merge equals one process:
    uv run python scripts/evaluation_run.py --source real --chain-model-dir <model> --chain-name main --skip-mc --chain-parts 3 --chain-part 1
    (the same with --chain-part 2 and --chain-part 3, at the same time)
    uv run python scripts/evaluation_run.py --source real --chain-name main --merge-median <part 1 folder> <part 2 folder> <part 3 folder>
A part reads only the rows of its own customers. With --skip-median and --mc-customers, the Monte Carlo runs read and build the
states of only the customers drawn for them (for example 6,000 of 396,249 test customers).
Optional --vaccine-categories <csv with columns disease, category>: without it the vaccine category split is not computed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from schedpred import config, evaluation, evaluation_truth

ORIGIN, TRAIN_START, DATA_END = config.FORECAST_ORIGIN, config.TRAIN_START, config.DATA_END  # replaced by --origin, --train-start, --data-end



def git_commit() -> str:
    """Short hash of the current commit of the code repository, or 'unknown' (written into the settings of every run)."""
    import subprocess

    try:
        return subprocess.run(["git", "-C", str(config.PROJECT_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def load_chain_model(args):
    """The predict_next and predict_with_days of the model of --chain-model-dir, for chain mode and the tuning of set (b).

    Input: the parsed arguments: --chain-model-kind "hazard" (a saved HazardModel folder) or "survformer" (a CQ-SurvFormer run folder,
    read with the vocabulary, settings and calendar of --shards-dir). Output: (predict_next, predict_with_days(states, days)), the two
    calls of the chaining driver. Example: --chain-model-kind survformer --chain-model-dir <run folder>/cluster_run
    --shards-dir ../data/processed/survformer_shards/pilot_50000.
    """
    from pathlib import Path

    if args.chain_model_kind == "survformer":
        if not args.shards_dir:
            raise SystemExit("--chain-model-kind survformer needs --shards-dir (the shard folder whose vocabulary the run was trained with)")
        from schedpred import survformer_training as st

        model = st.SurvFormerPredictor.from_run(Path(args.chain_model_dir), Path(args.shards_dir))
        return model.predict_next, model.predict_with_days
    from schedpred import hazard

    model = hazard.HazardModel.load(Path(args.chain_model_dir))
    return model.predict_next, lambda st, days: model.predict_next(st, visit_days=days)


def chain_part_ids(ids, part: int, parts: int) -> list:
    """The customer ids of part ``part`` (1 to ``parts``): the ids sorted, cut into ``parts`` contiguous pieces of almost equal size.

    Example: chain_part_ids(["c", "a", "e", "b", "d"], 1, 2) -> ["a", "b", "c"]; part 2 -> ["d", "e"].
    """
    if not 1 <= part <= parts:
        raise SystemExit(f"--chain-part must be between 1 and --chain-parts ({parts}), got {part}")
    return list(np.array_split(np.array(sorted(ids), dtype=object), parts)[part - 1])


def chain_customer_ids(tables: dict, chain_customers: int | None) -> list:
    """The test customers of the median path: every test customer (sorted), or a random subset of ``chain_customers`` (fixed seed,
    in the order drawn, which the Monte Carlo subset depends on)."""
    ids = sorted(tables["spells"][tables["spells"].split == "test"].customer_id.unique())
    if chain_customers:
        ids = list(np.random.default_rng(config.SEED).choice(ids, size=min(chain_customers, len(ids)), replace=False))
    return ids


def mc_customer_ids(ids: list, mc_customers: int | None) -> list:
    """The customers of the Monte Carlo runs: a random subset of ``mc_customers`` of ``ids`` (seed config.SEED + 1), or every one.

    Example: mc_customer_ids(ids of 39,717 test customers, 6000) -> 6,000 ids, the same ones in every process.
    """
    if mc_customers and mc_customers < len(ids):
        return list(np.random.default_rng(config.SEED + 1).choice(ids, size=mc_customers, replace=False))
    return list(ids)


def merge_counts(parts: list[dict]) -> dict:
    """The chain counts of one process from the counts of its parts: every count is summed, per step for n_no_date_by_step.

    Example: n_no_date_step1 3 and 4 -> 7; n_no_date_by_step {"1": 3} and {"1": 4, "2": 1} -> {"1": 7, "2": 1}.
    """
    out = {key: sum(p[key] for p in parts) for key in ("n_customers", "n_no_date_step1", "n_hit_step_cap", "n_stopped_at_horizon")}
    by_step: dict = {}
    for p in parts:
        for step, n in p["n_no_date_by_step"].items():
            by_step[int(step)] = by_step.get(int(step), 0) + n
    out["n_no_date_by_step"] = dict(sorted(by_step.items()))
    out["visit_day_level"] = parts[0].get("visit_day_level")
    return out


def merge_median(args, tables: dict, label: str, folder) -> None:
    """Put together the median paths of the parts of --chain-parts (each wrote predictions/chain_median.parquet and settings.json),
    check that every test customer is in exactly one part, and compute the chain metrics once over all customers.

    Writes the same files as one process with --skip-mc: predictions/chain_median.parquet, chain_steps.csv, chain_dose_sets.csv and
    settings.json, plus merged_from.json. Example: --merge-median <part 1 folder> <part 2 folder> <part 3 folder>.
    """
    import json
    from pathlib import Path

    from schedpred import evaluation_chain as ec

    settings = [json.loads((Path(f) / "settings.json").read_text()) for f in args.merge_median]
    if any("chain_part" not in s for s in settings):
        raise SystemExit("every folder of --merge-median must come from a run with --chain-part")
    parts = settings[0]["chain_parts"]
    same = ("chain_parts", "data", "model_dir", "origin", "data_end", "chain_customers", "chain_steps", "visit_day_level")
    for s in settings:
        for key in same:
            if s.get(key) != settings[0].get(key):
                raise SystemExit(f"the parts differ in {key}: {s.get(key)} and {settings[0].get(key)}")
    if sorted(s["chain_part"] for s in settings) != list(range(1, parts + 1)):
        raise SystemExit(f"parts 1 to {parts} are needed, each once; got {sorted(s['chain_part'] for s in settings)}")
    if settings[0]["data"] != label:
        raise SystemExit(f"the parts were run on {settings[0]['data']}, not on {label}")
    ids = chain_customer_ids(tables, settings[0]["chain_customers"])
    order = sorted(range(len(settings)), key=lambda i: settings[i]["chain_part"])
    chains, seen = [], set()
    for i in order:
        s, f = settings[i], Path(args.merge_median[i])
        expected = chain_part_ids(ids, s["chain_part"], parts)
        if s["customers_in_part"] != len(expected) or s["first_customer_id"] != str(expected[0]) or s["last_customer_id"] != str(expected[-1]):
            raise SystemExit(f"{f}: part {s['chain_part']} does not hold the customers expected for it")
        states = set(s["state_customer_ids"])
        if not states <= set(map(str, expected)) or states & seen:
            raise SystemExit(f"{f}: customers outside the part, or already in another part")
        seen |= states
        chain = pd.read_parquet(f / "predictions" / "chain_median.parquet")
        if not set(chain.customer_id.astype(str)) <= states:
            raise SystemExit(f"{f}: the median path holds customers that are not states of the part")
        chains.append(chain)
    # one process writes the steps in order and, within a step, the customers in id order; the parts cut the ids into
    # contiguous pieces, so a stable sort by chain_step gives the same rows in the same order
    chain = pd.concat(chains, ignore_index=True).sort_values("chain_step", kind="stable").reset_index(drop=True)
    counts = merge_counts([s["chain_counts"] for s in settings])
    chain.to_parquet(folder / "predictions" / "chain_median.parquet", index=False)
    truth = evaluation_truth.build_truth(tables["spells"], tables["visits"], tables["customer"], tables["candidates"], ORIGIN, DATA_END)
    truth = truth[truth.customer_id.astype(str).isin(seen)].reset_index(drop=True)
    out = ec.evaluate_chain_paths(chain, truth, ORIGIN)
    for k, v in out.items():
        v.to_csv(folder / f"{k}.csv", index=False)
        print(v.round(3).to_string(index=False))
    keep = {k: v for k, v in settings[0].items() if k not in ("chain_part", "customers_in_part", "first_customer_id", "last_customer_id",
                                                              "state_customer_ids", "chain_counts", "median_seconds", "commit")}
    (folder / "settings.json").write_text(json.dumps({**keep, "commit": git_commit(), "customers_in_median_path": len(seen),
        "chain_counts": counts, "median_seconds_of_parts": [settings[i]["median_seconds"] for i in order]}, indent=2, default=str))
    (folder / "merged_from.json").write_text(json.dumps(list(args.merge_median), indent=1))
    print("written", folder)


def run_chain_mode(args, tables: dict, label: str) -> None:
    """Chain steps 1 to 3 (median path) and Monte Carlo weekly demand of a saved model (--chain-model-kind hazard or survformer)."""
    import json
    import time
    from pathlib import Path

    from schedpred import evaluation_chain as ec
    from schedpred import preprocess_baseline as pb, preprocess_inputs as pi

    O, S, E = ORIGIN, TRAIN_START, DATA_END
    results = config.RESEARCH_PROJECT_ROOT / "experiments" / "results"
    name = f"{pd.Timestamp.now():%Y-%m-%d}_{args.source}_chain_{args.chain_name}"  # the date the run starts
    folder, n = results / name, 2
    while folder.exists():
        folder, n = results / f"{name}_{n}", n + 1
    (folder / "predictions").mkdir(parents=True)
    if args.merge_demand:
        merge_demand(args, tables, label, folder)
        return
    if args.merge_median:
        merge_median(args, tables, label, folder)
        return
    predict_next, with_days = load_chain_model(args)  # with_days: dose probabilities at the predicted day
    if args.chain_parts and getattr(args, "part_customer_ids", None) is not None:
        ids = list(args.part_customer_ids)  # chosen in main() from every test customer, before the tables of the part were read
    elif getattr(args, "chain_ids", None) is not None:
        ids = list(args.chain_ids)  # every test customer, chosen in main(); the tables hold only the Monte Carlo customers
    else:
        ids = chain_customer_ids(tables, args.chain_customers)
        if args.chain_parts:
            ids = chain_part_ids(ids, args.chain_part, args.chain_parts)
    mc_ids = mc_customer_ids(ids, args.mc_customers)
    t0 = time.time()
    # without the median path, only the Monte Carlo customers need a state
    state_ids = mc_ids if args.skip_median and not args.skip_mc else ids
    states = pi.build_states({k: tables[k] for k in ("customer", "dose_history", "regimen")}, O, S, E, customer_ids=list(state_ids))
    print(f"states: {len(states)} in {time.time() - t0:.0f} s")
    thr_file = Path(args.chain_model_dir) / "thresholds.json"  # the thresholds of the model being chained
    thr_dict = json.loads(thr_file.read_text())
    thr_a = ec.threshold_function(thr_dict)  # set (a): tuned at the true visit date, only for the step 1 disease-set metrics
    thr_b_dict = json.loads(Path(args.thresholds_b_file).read_text()) if args.thresholds_b_file else None
    thr = ec.threshold_function(thr_b_dict) if thr_b_dict is not None else thr_a  # set (b) for the point chain
    alpha = args.visit_day_level
    thr_names = {"thresholds_a_true_visit": thr_dict, f"thresholds_b_predicted_day_alpha_{alpha}": thr_b_dict,
                 "visit_day_level": alpha, "monte_carlo_dose_choice": args.mc_dose_choice}
    if not args.chain_parts and not args.skip_median:  # only the median path metrics use the truth
        truth = evaluation_truth.build_truth(tables["spells"], tables["visits"], tables["customer"], tables["candidates"], O, E)
        truth = truth[truth.customer_id.isin({s.customer_id for s in states})].reset_index(drop=True)
    counts = {}
    if not args.skip_median:
        t0 = time.time()
        chain, counts = ec.chain_states(states, predict_next, tables["regimen"], evaluation.CHAIN_STEPS_EVAL, "median", E, thr,
                                       predict_with_days=with_days, visit_day_level=alpha)
        print(f"median path: {time.time() - t0:.0f} s, counts {counts}")
        chain.to_parquet(folder / "predictions" / "chain_median.parquet", index=False)
        if args.chain_parts:  # one part of the customers: the metrics are computed once, over every part, by --merge-median
            (folder / "settings.json").write_text(json.dumps({"data": label, "model_dir": str(args.chain_model_dir), "commit": git_commit(),
                "origin": str(O.date()), "data_end": str(E.date()), "seed": config.SEED, "chain_steps": evaluation.CHAIN_STEPS_EVAL,
                "thresholds_json": str(thr_file), "thresholds_used": thr_dict, **thr_names, "chain_customers": args.chain_customers,
                "chain_part": args.chain_part, "chain_parts": args.chain_parts, "customers_in_part": len(ids),
                "first_customer_id": str(ids[0]), "last_customer_id": str(ids[-1]),
                "state_customer_ids": sorted(str(s.customer_id) for s in states), "chain_counts": counts,
                "median_seconds": round(time.time() - t0, 1)}, indent=2, default=str))
            print("written", folder)
            return
        out = ec.evaluate_chain_paths(chain, truth, O)
        for k, v in out.items():
            v.to_csv(folder / f"{k}.csv", index=False)
            print(v.round(3).to_string(index=False))
    if args.skip_mc:
        (folder / "settings.json").write_text(json.dumps({"data": label, "model_dir": str(args.chain_model_dir), "commit": git_commit(),
            "origin": str(O.date()), "data_end": str(E.date()), "seed": config.SEED, "chain_steps": evaluation.CHAIN_STEPS_EVAL,
            "thresholds_json": str(thr_file), "thresholds_used": thr_dict, **thr_names, "customers_in_median_path": len(states), "chain_counts": counts}, indent=2, default=str))
        print("written", folder)
        return
    scale_sample = float(tables.get("sample_scale", 1.0))
    mc_states = [s for s in states if s.customer_id in set(mc_ids)]
    t1 = time.time()
    mc, mc_counts = ec.monte_carlo_chains(mc_states, predict_next, tables["regimen"], args.mc_runs, E, evaluation.CHAIN_STEPS_DEMAND_MAX, model=args.chain_name,
                                           predict_with_days=with_days, first_run=args.mc_first_run,
                                           threshold=thr, dose_choice=args.mc_dose_choice)
    seconds = time.time() - t1
    print(f"Monte Carlo: {len(mc_states)} customers x K = {args.mc_runs}: {seconds:.0f} s, counts {mc_counts}")
    mc.to_parquet(folder / "predictions" / "chain_samples.parquet", index=False)
    weights = tables["customer"].drop_duplicates("customer_id").set_index("customer_id").sample_weight * scale_sample * len(ids) / len(mc_states)
    runs = ec.weekly_demand_by_run(mc, weights)
    runs.to_csv(folder / "demand_runs.csv", index=False)
    if args.mc_first_run != 1:  # a share of the runs: the tables are made when the folders are put together
        (folder / "settings.json").write_text(json.dumps({"data": label, "model_dir": str(args.chain_model_dir), "commit": git_commit(), "origin": str(O.date()), "data_end": str(E.date()), "seed": config.SEED, "mc_seed_of_customers": config.SEED + 1,
            "thresholds_json": str(thr_file), "thresholds_used": thr_dict, **thr_names, "customers_in_monte_carlo": len(mc_states),
            "mc_runs": args.mc_runs, "first_run": args.mc_first_run, "mc_weight_scale": scale_sample * len(ids) / len(mc_states),
            "monte_carlo_seconds": round(seconds, 1), "mc_counts": mc_counts}, indent=2, default=str))
        print("written", folder)
        return
    write_demand_tables(args, tables, label, folder, runs, args.mc_runs, counts, mc_counts, seconds, 0 if args.skip_median else len(states),
                        len(mc_states), scale_sample * len(ids) / len(mc_states), ids)
    print("written", folder)


def tune_thresholds_b_mode(args, tables: dict, label: str) -> None:
    """Tune threshold set (b) of a saved model (hazard or CQ-SurvFormer) on the dev customers, once for every alpha.

    The dev customers are the customers of the data given (the 50,000-customer pilot sample, --source real --sample 50000) with a true first
    visit after the origin. For each alpha the point chain's dose probabilities at the predicted day are used (predict_with_days of the model, that is predict_next with
    visit_days); the rule is the one of set (a). Writes thresholds_b_predicted_day_alpha_<alpha>.json into --thresholds-b-dir (default: the
    model folder), and prints and saves the time per alpha in tuning_b_settings.json.
    """
    import json
    import time
    from pathlib import Path

    from schedpred import evaluation_chain as ec
    from schedpred import preprocess_inputs as pi

    predict_next, with_days = load_chain_model(args)
    out_dir = Path(args.thresholds_b_dir or args.chain_model_dir)
    truth = evaluation_truth.build_truth(tables["spells"], tables["visits"], tables["customer"], tables["candidates"], ORIGIN, DATA_END)
    ids = sorted(truth[truth.visit_day_1.notna()].customer_id)
    t0 = time.time()
    states = pi.build_states({k: tables[k] for k in ("customer", "dose_history", "regimen")}, ORIGIN, TRAIN_START, DATA_END, customer_ids=ids)
    held = truth[truth.customer_id.isin({s.customer_id for s in states})]
    print(f"dev states: {len(states)} in {time.time() - t0:.0f} s")
    record = {"data": label, "model_dir": str(args.chain_model_dir), "commit": git_commit(), "origin": str(ORIGIN.date()),
              "dev_customers": len(states), "alphas": {}}
    for alpha in args.alphas:
        t1 = time.time()
        table, common, counts = ec.tune_predicted_day_thresholds(states, predict_next, held, alpha, with_days)
        path = out_dir / f"thresholds_b_predicted_day_alpha_{alpha}.json"
        path.write_text(json.dumps(ec.thresholds_as_dict(table, common), indent=1))
        record["alphas"][str(alpha)] = {"seconds": round(time.time() - t1, 1), "file": str(path), "common_threshold": common, **counts}
        print(f"alpha {alpha}: {time.time() - t1:.0f} s, common threshold {common}, written {path}")
    (out_dir / "tuning_b_settings.json").write_text(json.dumps(record, indent=1, default=str))


def merge_demand(args, tables, label, folder) -> None:
    """Put together the Monte Carlo runs made by several processes (each wrote demand_runs.csv and settings.json)."""
    import json
    from pathlib import Path

    parts, settings = [], []
    for f in args.merge_demand:
        parts.append(pd.read_csv(Path(f) / "demand_runs.csv", parse_dates=["week_start"]))
        settings.append(json.loads((Path(f) / "settings.json").read_text()))
    runs = pd.concat(parts, ignore_index=True)
    k = sorted(runs.sample_k.unique())
    if k != list(range(1, len(k) + 1)):
        raise ValueError(f"the runs must be numbered 1 to K without gaps, got {k}")
    mc_counts = {key: sum(s["mc_counts"][key] for s in settings) for key in ("n_runs", "n_no_date_step1", "n_hit_step_cap", "n_stopped_at_horizon")}
    mc_counts["n_customers"] = settings[0]["mc_counts"]["n_customers"]
    by_step: dict = {}
    for part in settings:  # customers who leave the chain for lack of a predicted visit, at every step, summed over the runs
        for step, n in part["mc_counts"].get("n_no_date_by_step", {}).items():
            by_step[str(step)] = by_step.get(str(step), 0) + n
    mc_counts["n_no_date_by_step"] = by_step
    seconds = sum(s["monte_carlo_seconds"] for s in settings)
    runs.to_csv(folder / "demand_runs.csv", index=False)
    args.chain_model_dir = settings[0].get("model_dir")  # the model of the merged runs goes into the settings of the merged folder
    write_demand_tables(args, tables, label, folder, runs, len(k), {}, mc_counts, seconds, settings[0].get("customers_in_median_path", 0),
                        settings[0]["customers_in_monte_carlo"], settings[0]["mc_weight_scale"], [])
    (folder / "merged_from.json").write_text(json.dumps(args.merge_demand, indent=1))
    print("written", folder)


def write_demand_tables(args, tables, label, folder, runs, n_runs, counts, mc_counts, seconds, n_states, n_mc, weight_scale, ids) -> None:
    """WAPE by horizon (total and existing customers only) and the weekly demand from the Monte Carlo runs."""
    import json

    from schedpred import evaluation_chain as ec
    from schedpred import preprocess_baseline as pb

    O, E = ORIGIN, DATA_END
    vd = tables.get("vaccine_disease_full", tables["vaccine_disease"])
    wd = tables["weekly_doses"]
    actual_all, info = pb.doses_by_disease(wd, vd)
    extra = None
    if args.demand_extra:
        d = pd.read_csv(args.demand_extra, parse_dates=["week_start"])
        extra = d[["disease", "week_start", "component_3"]].rename(columns={"component_3": "doses"})
    total = ec.wape_by_horizon(runs, actual_all, n_runs, O, extra)
    total.insert(0, "scope", "total (existing customers by chaining + new customers from the bottom-up baseline)" if extra is not None else "existing customers by chaining, against all actual doses")
    existing = wd[pd.to_datetime(wd.first_visit_week) <= O]
    actual_existing, _ = pb.doses_by_disease(existing, vd)
    only = ec.wape_by_horizon(runs, actual_existing, n_runs, O, None)
    only.insert(0, "scope", "existing customers only (actual doses of customers whose first visit is on or before the origin)")
    table = pd.concat([total, only], ignore_index=True)
    table.to_csv(folder / "demand_wape.csv", index=False)
    print(table.round(4).to_string(index=False))
    ec.weekly_demand(runs, n_runs).to_csv(folder / "demand_weekly.csv", index=False)
    (folder / "settings.json").write_text(json.dumps({
        "data": label, "model_dir": str(args.chain_model_dir), "origin": str(O.date()), "data_end": str(E.date()), "seed": config.SEED,
        "customers_in_median_path": n_states, "customers_in_monte_carlo": n_mc, "mc_runs": n_runs,
        "mc_weight_scale": weight_scale, "monte_carlo_seconds": round(seconds, 1),
        "chain_counts": counts, "mc_counts": mc_counts, "thresholds_json": str(Path(args.chain_model_dir) / "thresholds.json") if args.chain_model_dir else None, "commit": git_commit(), "demand_extra": args.demand_extra,
        "weekly_doses_left_out": {k: float(v) for k, v in info.items()}}, indent=2, default=str))
    print("written", folder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["synthetic", "real"], required=True)
    parser.add_argument("--sample", type=int, default=None, help="the sample folder part3_sample_<sample>; 500000 reads the full population of data/processed/")
    parser.add_argument("--run", action="append", default=[], help="a run folder with predictions/")
    parser.add_argument("--chain-model-dir", default=None, help="folder of a saved HazardModel or of a CQ-SurvFormer run (chain mode)")
    parser.add_argument("--chain-model-kind", choices=["hazard", "survformer"], default="hazard",
                        help="kind of the model of --chain-model-dir (survformer needs --shards-dir)")
    parser.add_argument("--shards-dir", default=None, help="shard folder of a CQ-SurvFormer run (its vocabulary, settings and calendar)")
    parser.add_argument("--chain-name", default="model")
    parser.add_argument("--demand-extra", default=None, help="demand_weekly.csv of the bottom-up baseline: its component 3 (new customers) is added")
    parser.add_argument("--visit_day_level", type=float, default=0.5,
                        help="alpha: the predicted day is the first day on which the chance of a visit reaches alpha (0.5 to 1, default 0.5)")
    parser.add_argument("--thresholds_b_file", default=None,
                        help="threshold set (b) of the point chain, tuned at the predicted day on the dev customers for THIS alpha (json like thresholds.json); "
                             "without it the point chain uses set (a), as before")
    parser.add_argument("--mc_dose_choice", choices=["sample", "threshold"], default="sample",
                        help="Monte Carlo: draw each dose by its probability (default) or keep the doses above the threshold set (b)")
    parser.add_argument("--tune-thresholds-b", action="store_true",
                        help="tune threshold set (b) of --chain-model-dir on the dev customers of the data given, for every --alphas")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.6, 0.7], help="levels alpha of the predicted day to tune set (b) for")
    parser.add_argument("--thresholds-b-dir", default=None, help="folder of the three threshold files (default: the model folder)")
    parser.add_argument("--mc-runs", type=int, default=evaluation.MONTE_CARLO_RUNS_PILOT)
    parser.add_argument("--mc-customers", type=int, default=None, help="size of the random customer subset of the Monte Carlo runs (fixed seed)")
    parser.add_argument("--mc-first-run", type=int, default=1, help="number of the first Monte Carlo run (to share the runs between processes)")
    parser.add_argument("--skip-median", action="store_true", help="skip the median path (done by another process)")
    parser.add_argument("--skip-mc", action="store_true", help="only the median path")
    parser.add_argument("--merge-demand", nargs="*", default=None, help="chain folders whose demand_runs.csv are put together (the runs numbered 1 to K)")
    parser.add_argument("--chain-customers", type=int, default=None, help="limit the number of test customers (default: all)")
    parser.add_argument("--chain-parts", type=int, default=None,
                        help="cut the test customers (sorted by id) into this many contiguous parts; with --chain-part, run the median path of one part")
    parser.add_argument("--chain-part", type=int, default=None, help="the part to run, 1 to --chain-parts (median path only, no metrics)")
    parser.add_argument("--merge-median", nargs="+", default=None,
                        help="the folders of every part: check them, put their median paths together and compute the chain metrics once")
    parser.add_argument("--resamples", type=int, default=evaluation.BOOTSTRAP_RESAMPLES)
    parser.add_argument("--vaccine-categories", default=None)
    parser.add_argument("--cindex-resamples", type=int, default=200, help="bootstrap resamples of the C-index (pairs are costly; the other metrics use --resamples)")
    for name in ("origin", "train-start", "data-end"):
        parser.add_argument(f"--{name}", type=pd.Timestamp, default=None, help=f"override the {name.replace('-', ' ')} of config.py (clause 1.2)")
    args = parser.parse_args()
    global ORIGIN, TRAIN_START, DATA_END
    ORIGIN, TRAIN_START, DATA_END = (args.origin or ORIGIN, args.train_start or TRAIN_START, args.data_end or DATA_END)
    if (args.chain_parts is None) != (args.chain_part is None):
        parser.error("give --chain-parts and --chain-part together")
    if args.chain_parts and (args.skip_median or not args.chain_model_dir):
        parser.error("--chain-part runs the median path of a model: give --chain-model-dir and no --skip-median")
    args.part_customer_ids, args.chain_ids, read_ids = None, None, None
    mc_only = (args.chain_model_dir and args.skip_median and not args.skip_mc and args.mc_customers
               and args.merge_demand is None and not args.merge_median and not args.tune_thresholds_b)
    if args.chain_parts or mc_only:  # read only the rows of the customers this process chains, so it needs far less memory
        _base, part3, _label = evaluation.part3_folder(args.source, args.sample)
        spells = pd.read_parquet(part3 / "spells.parquet", columns=["customer_id", "split"])
        ids = chain_customer_ids({"spells": spells}, args.chain_customers)
        if args.chain_parts:
            args.part_customer_ids = read_ids = chain_part_ids(ids, args.chain_part, args.chain_parts)
        else:
            args.chain_ids, read_ids = ids, mc_customer_ids(ids, args.mc_customers)
    # a part of the median path writes no demand table, so it skips the population's weekly counts
    tables, label = evaluation.load_tables(args.source, args.sample, customer_ids=read_ids, weekly_doses=not args.chain_parts)
    if args.tune_thresholds_b:
        tune_thresholds_b_mode(args, tables, label)
        return
    if args.chain_model_dir or args.merge_demand or args.merge_median:
        run_chain_mode(args, tables, label)
        return
    if not args.run:
        parser.error("give --run or --chain-model-dir")
    truth = evaluation_truth.build_truth(tables["spells"], tables["visits"], tables["customer"], tables["candidates"],
                                         ORIGIN, DATA_END)
    cats = None
    if args.vaccine_categories:
        table = pd.read_csv(args.vaccine_categories)
        cats = evaluation_truth.candidate_category_labels(tables["candidates"], tables["spells"], dict(zip(table.disease, table.category)))
    true_sets = evaluation_truth.true_dose_sets_step1(tables["dose_history"], truth, ORIGIN)
    groups6 = evaluation_truth.candidate_vaccine_groups(tables["candidates"], tables["spells"], tables["customer"], ORIGIN)
    all_preds, all_thresholds = {}, {}
    for run in args.run:
        thr_file = next((f for f in (Path(run) / "thresholds.json", Path(run) / "model" / "thresholds.json") if f.exists()), None)
        if thr_file is None:
            raise SystemExit(f"{run}: no thresholds.json (every model brings the thresholds it chose on the held-out set of the training period)")
        pred = evaluation.read_prediction(run)
        all_preds[Path(run).name], all_thresholds[Path(run).name] = pred, json.loads(thr_file.read_text())
        out = evaluation.evaluate_run(run, pred, truth, json.loads(thr_file.read_text()), args.resamples, cats,
                                  visit_day_level=args.visit_day_level, vaccine_groups=groups6, cindex_resamples=args.cindex_resamples,
                                  candidates=tables["candidates"], spells=tables["spells"], true_dose_sets=true_sets)
        print(run)
        print(out["timing"][["cutoff_days", "auc", "brier"]].to_string(index=False))
    if len(all_preds) > 1:  # paired bootstrap between the models on the disease-level metrics, against the first run
        reference = Path(args.run[0]).name
        table = evaluation.compare_dose_metrics(all_preds, all_thresholds, truth, reference, args.resamples)
        table.to_csv(Path(args.run[0]) / "metrics" / f"dose_comparison_to_{reference}.csv", index=False)
        print("paired comparison written:", Path(args.run[0]) / "metrics" / f"dose_comparison_to_{reference}.csv")


if __name__ == "__main__":
    main()
