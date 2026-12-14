"""Train the two-part hazard model and write its predictions.

Command (Mac, local; CPU only):
    uv run python scripts/hazard_train.py --source synthetic --pilot
    uv run python scripts/hazard_train.py --source real --pilot

What it does
1. Reads the shared inputs of part 3 of the data contract (spells, visits, candidates) and the cleaned
   customer table, from data/synthetic/processed/ (--source synthetic) or data/processed/ (--source real).
   With --source real --pilot the part 3 tables come from the smallest sample folder data/processed/part3_sample_<N>/.
2. Fits the model on the training spells with every customer (customer share 1.0, written in settings.json); keeps every visit day (label 1) and one random
   no-visit day (label 0) per customer and calendar-week block (--no-visit-block-days 7 or 14, weight = number of no-visit days in the block); the dose part has no class weights and no dropped rows. Writes stage_resources.csv.
3. Writes experiments/results/<date>_hazard_<pilot|main>/: settings.json, metrics_train.csv, the coefficients of both parts,
   the fitted model, the holiday cross-check against calendar_week, and predictions/next_visit.parquet and
   predictions/dose_probs.parquet for the test spells (clauses 5.2 and 5.3).
The test year is never used for fitting or for the thresholds. A run never overwrites an existing results folder.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import log_loss, roc_auc_score

from schedpred import config, groups, preprocess_inputs
from schedpred import hazard as hz
from schedpred import hazard_inputs as ph

RESULTS_DIR = config.RESEARCH_PROJECT_ROOT / "experiments" / "results"


def read_table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read one parquet table. List columns of the shared inputs are skipped by naming the columns needed
    (pandas cannot rebuild the list types on this machine), so the file is read with pyarrow."""
    return pq.read_table(path, columns=columns).to_pandas(ignore_metadata=True)


def locate_tables(source: str, pilot: bool, part3_name: str | None = None) -> tuple[Path, Path]:
    """Folders of the part 2 and part 3 tables. Input: source ('synthetic' or 'real'), pilot flag, optional folder name of part 3.
    Output: (folder with customer and calendar_week, folder with spells, visits, candidates)."""
    base = (config.SYNTHETIC_DIR / "processed") if source == "synthetic" else config.PROCESSED_DIR
    part3 = base
    if part3_name:  # a named folder, for example part3_sample_20000
        part3 = base / part3_name
    elif source == "real" and pilot:
        samples = sorted(base.glob("part3_sample_*"), key=lambda p: int(re.sub(r"\D", "", p.name) or 0))
        if samples:
            part3 = samples[0]
    return base, part3


def git_commit() -> str:
    """Short hash of the current commit of the code repository, or 'unknown'."""
    try:
        return subprocess.run(["git", "-C", str(config.PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def today() -> str:
    """Today's date as yyyy-mm-dd (the first part of a results folder name)."""
    return datetime.date.today().isoformat()


def unused_folder(name: str) -> Path:
    """A results folder that does not exist yet (adds _2, _3 ... when the name is taken)."""
    folder = RESULTS_DIR / name
    n = 2
    while folder.exists():
        folder = RESULTS_DIR / f"{name}_{n}"
        n += 1
    return folder


def stop_if_weekdays_differ(check: pd.DataFrame, folder: Path) -> None:
    """Write weekday_check.csv and stop when a weekday's kept weights differ from its true no-visit days by more than 1%.

    Input: the table of ``hazard_inputs.no_visit_weight_check`` and the results folder. The weighted no-visit rows must represent every
    weekday, or the weekday terms of the model are biased. Nothing else is written after the stop (the folder keeps only the check and, in the inputs stage, nothing that can be fitted).
    """
    folder.mkdir(parents=True, exist_ok=True)
    check.to_csv(folder / "weekday_check.csv", index=False)
    if check["outside_tolerance"].any():
        worst = check.loc[check["difference_share"].abs().idxmax()]
        raise SystemExit(f"STOP: weekday {worst['weekday']} differs by {worst['difference_share']:+.2%} between the kept weights and the true no-visit days "
                         f"(more than {ph.WEEKDAY_TOLERANCE:.0%}). Check the draw of no-visit days; see {folder / 'weekday_check.csv'}.")


def run_inputs_stage(args, started, spells, customer, visits, candidates, origin, dose_feat, part3, n_visits_dropped, stage_lines, open_state=None) -> None:
    """Stage inputs (runs on the Mac, reads customer ids): build the date-part inputs and write them as anonymous numbers.

    Writes experiments/results/<date>_hazard_<pilot|main>_inputs/ with date_matrix.npy, date_label.npy, date_training_weight.npy,
    date_preprocessor.json, manifest.json, settings.json, weekday_check.csv, stage_resources.csv and handover.json (folder, commit, time, size, peak memory, scan for identifiers). Nothing with a customer id or a date leaves the Mac.
    """
    inputs = hz.prepare_date_part(spells, customer, visits, candidates, origin, args.no_visit_block_days, args.seed,
                                  dose_feat, stage_lines, open_state)
    folder = unused_folder(f"{today()}_hazard_{'pilot' if args.pilot else 'main'}_inputs")
    settings = {"stage": "inputs", "source": args.source, "pilot": args.pilot, "part3_folder": str(part3), "origin": str(origin.date()),
                "no_visit_block_days": args.no_visit_block_days, "seed": args.seed,
                "customer_share": 1.0, "validation_share": ph.HAZARD_VALIDATION_CUSTOMER_SHARE, "validation_seed": ph.HAZARD_VALIDATION_CUSTOMER_SEED,
                "n_rows_full": inputs.n_rows_full, "n_label1_rows": inputs.n_label1, "visits_dropped_not_entered_before_origin": int(n_visits_dropped),
                "commit": git_commit()}
    stop_if_weekdays_differ(inputs.weekday_check, folder)
    with hz.StageTimer(stage_lines, "mac", "write anonymous inputs", len(inputs.matrix), inputs.matrix.shape[1]):
        manifest = ph.write_anonymous_date_inputs(folder, inputs.matrix, inputs.label, inputs.training_weight, inputs.date_pre, settings, shuffle_seed=args.seed)
    settings["seconds"] = round(time.time() - started, 1)
    (folder / "settings.json").write_text(json.dumps(settings, indent=1))
    hz.write_stage_resources(stage_lines, folder / "stage_resources.csv")
    # handover to the Cluster runner: folder, code commit, build time, size on disk, peak memory and the scan for identifiers
    scan = ph.scan_anonymous_folder(folder, identifier_values=pd.concat([spells["customer_id"], spells["spell_id"]]).drop_duplicates())
    handover = {"folder": str(folder), "code_commit": settings["commit"], "build_seconds": settings["seconds"], "size_bytes": scan["size_bytes"],
                "peak_memory_bytes": max((line["peak_memory_bytes_after"] for line in stage_lines), default=0), "rows": manifest["rows"],
                "columns": manifest["columns"], "no_identifier_found": scan["ok"], "scan_problems": scan["problems"]}
    (folder / "handover.json").write_text(json.dumps(handover, indent=1))
    print(json.dumps({"folder": str(folder), "rows": manifest["rows"], "columns": manifest["columns"], **settings, "handover": handover}, indent=1, default=str))


def candidate_files(part3: Path) -> list[Path]:
    """The candidate table of a part 3 folder: candidates.parquet, or else every candidates_part_*.parquet in name order.

    Input: the part 3 folder. Output: the list of files to read as one table. The full population is written in parts of 25,000
    customers (candidates_part_000.parquet, candidates_part_001.parquet, ...); a sample is one file. Both forms at once, or neither,
    stop the run. Example: a folder with three part files gives those three paths; a sample folder gives [candidates.parquet].
    """
    single, parts = part3 / "candidates.parquet", sorted(part3.glob("candidates_part_*.parquet"))
    if single.exists() and parts:
        raise ValueError(f"{part3} holds both candidates.parquet and {len(parts)} candidates_part files: keep one form")
    if not (single.exists() or parts):
        raise FileNotFoundError(f"no candidates.parquet or candidates_part_*.parquet in {part3}")
    return [single] if single.exists() else parts


def make_group_loader(base: Path, part3: Path, origin: pd.Timestamp, regimen: pd.DataFrame):
    """The function that reads the tables of ONE group of customers for ``hazard.prepare_date_part_in_groups``.

    Input: the folders of the part 2 and part 3 tables, the origin and the regimen table. Output: ``load_group(group_ids, group_spells)`` that returns a
    dictionary with visits (known at the origin), candidates (the columns the two parts use), dose_feat (past switches and delays) and
    open_state (open planned-dose state on each spell's start date), reading only the needed columns and only the rows of the group.
    """
    visit_columns = ["customer_id", "visit_date", "source", "n_doses", "days_since_previous_visit", "is_entered_before_origin"]
    if "entered_in_system_date" in pq.read_schema(part3 / "visits.parquet").names:
        visit_columns.append("entered_in_system_date")
    candidate_columns = ["spell_id", "candidate_id", "disease", "regimen_id", "dose_no", "candidate_kind", "days_until_due_date", "is_interval_missing",
                         "has_open_planned_dose", "open_planned_dose_age_days", "is_given_at_next_visit", "is_completed_regimen", "n_doses_received",
                         "days_since_last_dose", "is_within_launched_age_range", "is_older_than_every_max_age", "has_waiting_time_regimen", "waiting_time_end_date"]
    dose_columns = ["customer_id", "patient_regimen_id", "regimen_id", "dose_no", "vaccine_id", "source", "completed_on", "schedule_created_at"]
    cand_files = candidate_files(part3)
    cand_source = cand_files[0] if len(cand_files) == 1 else [str(f) for f in cand_files]

    def load_group(group_ids, group_spells):
        ids = list(group_ids)
        visits = pq.read_table(part3 / "visits.parquet", columns=visit_columns, filters=[("customer_id", "in", ids)]).to_pandas(ignore_metadata=True)
        visits = visits[visits["is_entered_before_origin"].astype(bool)].drop(columns="is_entered_before_origin")
        candidates = pq.read_table(cand_source, columns=candidate_columns,
                                   filters=[("spell_id", "in", list(group_spells["spell_id"]))]).to_pandas(ignore_metadata=True)
        doses = pq.read_table(base / "dose_history.parquet", columns=dose_columns, filters=[("customer_id", "in", ids)]).to_pandas(ignore_metadata=True)
        anchors = pd.DataFrame({"anchor_id": group_spells["spell_id"], "customer_id": group_spells["customer_id"],
                                "step_date": pd.to_datetime(group_spells["start_date"])})
        anchors = anchors[anchors["step_date"] <= origin]
        given = preprocess_inputs.doses_at({"dose_history": doses, "regimen": regimen}, anchors, origin, config.TEST_END)
        dose_feat = ph.dose_history_features(given, anchors.set_index("anchor_id")["step_date"], key="anchor_id",
                                             all_keys=group_spells["spell_id"].drop_duplicates()).rename(columns={"anchor_id": "spell_id"})
        # the open planned-dose state: a training spell on its start date, a test spell (open at the origin) on the origin
        open_date = np.where(group_spells["split"] == "train", pd.to_datetime(group_spells["start_date"]), origin) if "split" in group_spells else pd.to_datetime(group_spells["start_date"])
        open_state = ph.open_planned_dose_state(doses, group_spells.assign(open_date=open_date), "open_date")
        return {"visits": visits, "candidates": candidates, "dose_feat": dose_feat, "open_state": open_state}

    return load_group


def run_inputs_stage_by_groups(args, started, base: Path, part3: Path, origin: pd.Timestamp) -> None:
    """Stage inputs by groups of customers: the same anonymous files as ``run_inputs_stage``, with memory that does not grow with the customers.

    The tables are never read whole: for each group of ``--customers-per-group`` customers (default 100,000) the loader reads only the needed columns
    and only the rows of that group (parquet filters on customer_id or spell_id): visits (known at the origin), the seven candidate columns the date part
    uses, and eight dose-history columns. Past switches and delays and the open planned-dose state of the group's spells are computed from the group's
    dose rows. The matrix is written in chunks, shuffled. Output folder and files as in ``run_inputs_stage``; handover.json has the peak memory.
    """
    customer = read_table(base / "customer.parquet", ["customer_id", "birth_date", "sex", "first_visit_date"])
    spells = pd.read_parquet(part3 / "spells.parquet")
    regimen = pd.read_parquet(base / "regimen.parquet")
    entered = read_table(part3 / "visits.parquet", ["is_entered_before_origin"])["is_entered_before_origin"].astype(bool)
    n_visits_dropped = int((~entered).sum())
    del entered
    load_group = make_group_loader(base, part3, origin, regimen)

    stage_lines: list = []
    folder = unused_folder(f"{today()}_hazard_{'pilot' if args.pilot else 'main'}_inputs")
    settings = {"stage": "inputs", "source": args.source, "pilot": args.pilot, "part3_folder": str(part3), "origin": str(origin.date()),
                "no_visit_block_days": args.no_visit_block_days, "seed": args.seed,
                "customer_share": 1.0, "validation_share": ph.HAZARD_VALIDATION_CUSTOMER_SHARE, "validation_seed": ph.HAZARD_VALIDATION_CUSTOMER_SEED,
                "visits_dropped_not_entered_before_origin": n_visits_dropped, "commit": git_commit()}
    inputs = hz.prepare_date_part_in_groups(spells, customer, origin, load_group, args.no_visit_block_days, args.seed, args.customers_per_group,
                                            stage_lines, folder, settings, shuffle_seed=args.seed)
    stop_if_weekdays_differ(inputs.weekday_check, folder)
    dose = hz.prepare_dose_part_in_groups(spells, customer, load_group, args.customers_per_group, stage_lines, folder, shuffle_seed=args.seed)
    inputs.manifest.update(dose.manifest)
    (folder / "manifest.json").write_text(json.dumps(inputs.manifest, indent=1))
    settings.update({"n_rows_full": inputs.n_rows_full, "n_label1_rows": inputs.n_label1, "customers_per_group": args.customers_per_group, "n_groups": inputs.n_groups,
                     "seconds": round(time.time() - started, 1)})
    (folder / "settings.json").write_text(json.dumps(settings, indent=1))
    hz.write_stage_resources(stage_lines, folder / "stage_resources.csv")
    scan = ph.scan_anonymous_folder(folder, identifier_values=pd.concat([spells["customer_id"], spells["spell_id"]]).drop_duplicates())
    manifest = inputs.manifest
    handover = {"folder": str(folder), "code_commit": settings["commit"], "build_seconds": settings["seconds"], "size_bytes": scan["size_bytes"],
                "peak_memory_bytes": max((line["peak_memory_bytes_after"] for line in stage_lines), default=0), "rows": manifest["rows"],
                "columns": manifest["columns"], "dose_rows": manifest["dose_rows"], "dose_columns": manifest["dose_columns"], "n_groups": inputs.n_groups, "no_identifier_found": scan["ok"], "scan_problems": scan["problems"]}
    (folder / "handover.json").write_text(json.dumps(handover, indent=1))
    print(json.dumps({"folder": str(folder), "rows": manifest["rows"], "columns": manifest["columns"], **settings, "handover": handover}, indent=1, default=str))


def run_fit_stage(args, started) -> None:
    """Stage fit (runs on the cluster CPU): fit the date part on the anonymous inputs of the stage inputs and write the coefficients.

    Reads --input-folder; writes experiments/results/<date>_hazard_<pilot|main>_fit/ with date_part.npz, date_preprocessor.json,
    coefficients_date_part.csv, settings.json and stage_resources.csv. It never reads a customer id, and a run never overwrites a folder.
    """
    if not args.input_folder:
        raise SystemExit("--input-folder is required for --stage fit")
    stage_lines: list = []
    with hz.StageTimer(stage_lines, "cluster", "read anonymous inputs"):
        matrix, label, weight, preprocessor, manifest = ph.read_anonymous_date_inputs(Path(args.input_folder))
    date_part = hz.fit_date_part(matrix, label, weight, args.C, args.max_iter, stage_lines, machine="cluster")
    folder = unused_folder(f"{today()}_hazard_{'pilot' if args.pilot else 'main'}_fit")
    hz.save_date_part(folder, preprocessor, date_part)
    pd.DataFrame({"column": preprocessor.column_names, "coefficient": date_part.coefficients}).to_csv(folder / "coefficients_date_part.csv", index=False)
    dose_info = {}
    if (Path(args.input_folder) / "dose_matrix.npy").exists():  # inputs built with the dose part: fit it too (no class weights, no dropped rows)
        with hz.StageTimer(stage_lines, "cluster", "dose part: read and fit"):
            dose_matrix = np.load(Path(args.input_folder) / "dose_matrix.npy")
            dose_label = np.load(Path(args.input_folder) / "dose_label.npy").astype(int)
            dose_weight = np.load(Path(args.input_folder) / "dose_weight.npy")
            dose_pre = ph.HazardPreprocessor.load(Path(args.input_folder) / "dose_preprocessor.json")
            dose_part = hz.DosePartModel(C=args.C, max_iter=args.max_iter).fit(dose_matrix, dose_label, dose_weight)
        hz.save_dose_part(folder, dose_pre, dose_part)
        pd.DataFrame({"column": dose_pre.column_names, "coefficient": dose_part.coefficients}).to_csv(folder / "coefficients_dose_part.csv", index=False)
        dose_info = {"dose_rows": int(len(dose_matrix)), "dose_columns": int(dose_matrix.shape[1]), "dose_iterations": dose_part.n_iter}
    settings = {"stage": "fit", "input_folder": str(args.input_folder), "rows": manifest["rows"], "columns": manifest["columns"], "C": args.C,
                "max_iter": args.max_iter, "solver": "lbfgs", "iterations": date_part.n_iter, "no_visit_block_days": manifest.get("no_visit_block_days"),
                "seed": manifest.get("seed"), "commit": git_commit(), "seconds": round(time.time() - started, 1), **dose_info}
    (folder / "settings.json").write_text(json.dumps(settings, indent=1))
    hz.write_stage_resources(stage_lines, folder / "stage_resources.csv")
    print(json.dumps({"folder": str(folder), **settings}, indent=1, default=str))


def run_assemble_stage(args, started, base: Path, part3: Path, origin: pd.Timestamp) -> None:
    """Stage assemble (Mac, no training): put the coefficients fitted on the cluster together with the thresholds into one saved HazardModel.

    Reads --fit-folder (the cluster's fit results copied back: date_part.npz, dose_part.npz and the two preprocessor files). Builds the dose rows of the
    held-out 15% of the training customers (the cluster never saw them), applies the fitted dose part, tunes the thresholds with the shared rule
    (``hazard.tune_thresholds``) and writes experiments/results/<date>_hazard_<pilot|main>_model/ (the format of ``HazardModel.save``, with thresholds.json and
    threshold_table.csv, and heldout_dose_probabilities.parquet: the held-out dose rows the thresholds were tuned on, with their probability, true label and
    age group). This folder is the --chain-model-dir of scripts/evaluation_run.py. Nothing is fitted here.
    """
    if not args.fit_folder:
        raise SystemExit("--fit-folder is required for --stage assemble")
    fit = Path(args.fit_folder)
    for name in ("date_part.npz", "dose_part.npz", "date_preprocessor.json", "dose_preprocessor.json"):
        if not (fit / name).exists():
            raise SystemExit(f"{fit / name} is missing: the fit stage must run on inputs built with the dose part")
    customer = read_table(base / "customer.parquet", ["customer_id", "birth_date", "sex", "first_visit_date"])
    spells = pd.read_parquet(part3 / "spells.parquet")
    regimen = pd.read_parquet(base / "regimen.parquet")
    load_group = make_group_loader(base, part3, origin, regimen)
    train = spells[spells["split"] == "train"]
    ids = pd.Index(train["customer_id"].unique())
    held_ids = ids[ph.hazard_is_validation_customer(ids.to_numpy(), seed=ph.HAZARD_VALIDATION_CUSTOMER_SEED)]
    stage_lines: list = []
    parts = {}
    for name in ("date", "dose"):
        data = np.load(fit / f"{name}_part.npz")
        parts[name] = hz.LogisticPart(C=float(data["C"]), coefficients=data["coefficients"], intercept=float(data["intercept"]))
    date_pre, dose_pre = ph.HazardPreprocessor.load(fit / "date_preprocessor.json"), ph.HazardPreprocessor.load(fit / "dose_preprocessor.json")
    rows = []
    with hz.StageTimer(stage_lines, "mac", "held-out dose rows", len(held_ids)):
        for first in range(0, len(held_ids), args.customers_per_group):
            group_ids = held_ids[first:first + args.customers_per_group]
            group_spells = train[train["customer_id"].isin(group_ids)]
            data = load_group(group_ids, group_spells)
            feat = ph.spell_features(group_spells, data["visits"], customer, data["dose_feat"])
            candidates = data["candidates"]
            rows.append(ph.build_candidate_rows(group_spells, feat, candidates[candidates["spell_id"].isin(feat["spell_id"])]))
    dose_val = pd.concat(rows, ignore_index=True)
    model = hz.HazardModel(date_pre=date_pre, date_part=parts["date"], dose_pre=dose_pre, dose_part=parts["dose"])
    with hz.StageTimer(stage_lines, "mac", "thresholds on held-out customers", len(dose_val)):
        validation = hz.validation_with_probabilities(dose_val, train, customer, dose_pre, parts["dose"])
        model.thresholds, model.threshold_table, _frames = hz.tune_thresholds(validation) if len(dose_val) else ({"all": 0.5}, None, None)
    folder = unused_folder(f"{today()}_hazard_{'pilot' if args.pilot else 'main'}_model")
    model.save(folder)
    if model.threshold_table is not None:
        model.threshold_table.to_csv(folder / "threshold_table.csv", index=False)
    # the exact rows the thresholds were tuned on, so precision, recall and F1 can be drawn against the threshold afterwards
    validation.to_parquet(folder / "heldout_dose_probabilities.parquet", index=False)
    settings = {"stage": "assemble", "fit_folder": str(fit), "origin": str(origin.date()), "held_out_customers": int(len(held_ids)), "held_out_dose_rows": int(len(dose_val)),
                "thresholds": model.thresholds, "heldout_dose_probabilities": {
                    "file": "heldout_dose_probabilities.parquet",
                    "rows": "one per candidate dose of a held-out training spell that ended with a visit (the input of hazard.tune_thresholds)",
                    "columns": {"spell_id": "spell", "customer_id": "held-out training customer", "candidate_id": "candidate dose",
                                "diseases": "diseases the dose covers", "is_given_at_next_visit": "true label: 1 if given at the visit that ended the spell",
                                "sample_weight": "customer weight", "prob": "probability of the fitted dose part",
                                "age_group": "age bin of the customer at the visit"}},
                "commit": git_commit(), "seconds": round(time.time() - started, 1)}
    (folder / "settings.json").write_text(json.dumps(settings, indent=1, default=str))
    hz.write_stage_resources(stage_lines, folder / "stage_resources.csv")
    print(json.dumps({"folder": str(folder), **settings}, indent=1, default=str))


def run_predict_stage(args, started, base: Path, part3: Path, origin: pd.Timestamp) -> None:
    """Stage predict (Mac, no training): the next-visit and dose probabilities of the test customers at the origin, in blocks of customers.

    Reads --model-folder (written by the stage assemble). For each block of --predict-block customers it reads only that block's rows, builds the spell
    features and calls ``HazardModel.predict_frames`` (the dose probabilities are computed at the median day of each customer), and appends the block to
    experiments/results/<date>_hazard_<pilot|main>_predict/predictions/next_visit.parquet and dose_probs.parquet (clauses 5.2 and 5.3: every test customer,
    every candidate and disease). thresholds.json is copied next to them. Time and peak memory per block go to stage_resources.csv.
    """
    import pyarrow as pa
    if not args.model_folder:
        raise SystemExit("--model-folder is required for --stage predict")
    model = hz.HazardModel.load(Path(args.model_folder))
    customer = read_table(base / "customer.parquet", ["customer_id", "birth_date", "sex", "first_visit_date"])
    spells = pd.read_parquet(part3 / "spells.parquet")
    regimen = pd.read_parquet(base / "regimen.parquet")
    load_group = make_group_loader(base, part3, origin, regimen)
    test = spells[spells["split"] == "test"]
    ids = pd.Index(test["customer_id"].unique())
    folder = unused_folder(f"{today()}_hazard_{'pilot' if args.pilot else 'main'}_predict")
    out = folder / "predictions"
    out.mkdir(parents=True)
    writers: dict = {}
    stage_lines: list = []
    n_customers = n_dose_rows = 0
    for first in range(0, len(ids), args.predict_block):
        group_ids = ids[first:first + args.predict_block]
        block_spells = test[test["customer_id"].isin(group_ids)].reset_index(drop=True)
        with hz.StageTimer(stage_lines, "mac", f"predict block {first // args.predict_block + 1}", len(group_ids)):
            data = load_group(group_ids, block_spells)
            feat = ph.spell_features(block_spells, data["visits"], customer, data["dose_feat"])
            cand = data["candidates"]
            cand = cand[cand["spell_id"].isin(feat["spell_id"])]
            waited = block_spells.set_index("spell_id")["days_waited_at_origin"].reindex(feat["spell_id"]).fillna(0).to_numpy().astype(np.int64)
            prediction, _info = model.predict_frames(feat, cand, waited, open_state=data["open_state"])
            born = pd.to_datetime(customer.set_index("customer_id")["birth_date"]).reindex(feat["customer_id"])
            age_group = pd.Series(groups.age_bin(born.reset_index(drop=True), origin).astype(str).to_numpy(), index=feat["customer_id"].to_numpy())
            visit, doses = hz.prediction_frames(prediction, origin, 1, waited, model.thresholds, age_group)
            for name, frame in (("next_visit", visit), ("dose_probs", doses)):
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if name not in writers:
                    writers[name] = pq.ParquetWriter(out / f"{name}.parquet", table.schema)
                writers[name].write_table(table)
            n_customers += len(visit)
            n_dose_rows += len(doses)
    for writer in writers.values():
        writer.close()
    (folder / "thresholds.json").write_text(json.dumps(model.thresholds, indent=1))
    settings = {"stage": "predict", "model_folder": str(args.model_folder), "origin": str(origin.date()), "predict_block": args.predict_block, "customers": n_customers,
                "dose_rows": n_dose_rows, "commit": git_commit(), "seconds": round(time.time() - started, 1)}
    (folder / "settings.json").write_text(json.dumps(settings, indent=1))
    hz.write_stage_resources(stage_lines, folder / "stage_resources.csv")
    print(json.dumps({"folder": str(folder), **settings}, indent=1, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["synthetic", "real"], required=True)
    parser.add_argument("--pilot", action="store_true", help="small trial run (folder name ends with _pilot)")
    parser.add_argument("--no-visit-block-days", type=int, choices=[7, 14], default=7,
                        help="length of the calendar-week blocks of no-visit days: one random no-visit day is kept per customer and block")
    parser.add_argument("--stage", choices=["all", "inputs", "fit", "assemble", "predict"], default="all",
                        help="all: everything in one process (small runs); inputs: build the anonymous date-part inputs (Mac); "
                             "fit: fit the date part on those inputs (cluster CPU, needs --input-folder)")
    parser.add_argument("--model-folder", default=None, help="stage predict: the model folder written by the stage assemble")
    parser.add_argument("--predict-block", type=int, default=2000, help="stage predict: customers per block")
    parser.add_argument("--fit-folder", default=None, help="stage assemble: the results folder written by the stage fit (copied back from the cluster)")
    parser.add_argument("--input-folder", default=None, help="stage fit: the results folder written by the stage inputs")
    parser.add_argument("--origin", required=True, help="forecast origin and training cut-off, for example 2025-10-31")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--customers-per-group", type=int, default=100_000,
                        help="stage inputs: the date-part inputs are built for this many customers at a time, so memory does not grow with the customers")
    parser.add_argument("--part3-folder", default=None, help="folder of part 3 under data/processed, for example part3_sample_20000")
    args = parser.parse_args()
    started = time.time()
    if args.stage == "fit":
        run_fit_stage(args, started)
        return

    base, part3 = locate_tables(args.source, args.pilot, args.part3_folder)
    if args.stage == "inputs":
        run_inputs_stage_by_groups(args, started, base, part3, pd.Timestamp(args.origin).normalize())
        return
    if args.stage == "predict":
        run_predict_stage(args, started, base, part3, pd.Timestamp(args.origin).normalize())
        return
    if args.stage == "assemble":
        run_assemble_stage(args, started, base, part3, pd.Timestamp(args.origin).normalize())
        return
    customer = pd.read_parquet(base / "customer.parquet")
    spells = pd.read_parquet(part3 / "spells.parquet")
    origin = pd.Timestamp(args.origin).normalize()
    visit_columns = ["customer_id", "visit_date", "source", "n_doses", "days_since_previous_visit", "is_entered_before_origin"]
    if "entered_in_system_date" in pq.read_schema(part3 / "visits.parquet").names:
        visit_columns.append("entered_in_system_date")  # the date each visit entered the system (from the shared inputs, when present)
    visits = read_table(part3 / "visits.parquet", visit_columns)
    n_visits_all = len(visits)
    visits = visits[visits["is_entered_before_origin"].astype(bool)].drop(columns="is_entered_before_origin")  # only visits known at the origin
    n_visits_dropped = n_visits_all - len(visits)
    visits_known_date_used = "entered_in_system_date" in visits.columns
    candidates = pd.concat([pd.read_parquet(f) for f in candidate_files(part3)], ignore_index=True)
    calendar_week = pd.read_parquet(base / "calendar_week.parquet") if (base / "calendar_week.parquet").exists() else None

    # past product switches and delays at each spell start: the same doses_at function as CustomerState.doses
    tables = {"dose_history": pd.read_parquet(base / "dose_history.parquet"), "regimen": pd.read_parquet(base / "regimen.parquet")}
    anchors = pd.DataFrame({"anchor_id": spells["spell_id"], "customer_id": spells["customer_id"], "step_date": pd.to_datetime(spells["start_date"])})
    anchors = anchors[anchors["step_date"] <= origin]  # a spell that starts after the origin gets the missing flag
    doses = preprocess_inputs.doses_at(tables, anchors, origin, config.TEST_END)
    dose_feat = ph.dose_history_features(doses, anchors.set_index("anchor_id")["step_date"], key="anchor_id", all_keys=spells["spell_id"].drop_duplicates()).rename(columns={"anchor_id": "spell_id"})
    # open planned-dose state of each spell: the shared function, one call, one date per spell (training spell: its start date; test spell: the origin)
    state_dates = spells.assign(open_date=np.where(spells["split"] == "train", pd.to_datetime(spells["start_date"]), origin))
    open_state_started = time.time()
    open_state = ph.open_planned_dose_state(tables["dose_history"], state_dates, "open_date")
    print(f"open_planned_doses_at: {len(open_state):,} spells in {time.time() - open_state_started:.1f} seconds")
    del doses, tables
    stage_lines: list = []  # one line per stage: seconds, rows, columns, peak memory (stage_resources.csv)
    if args.stage == "inputs":
        run_inputs_stage(args, started, spells, customer, visits, candidates, origin, dose_feat, part3, n_visits_dropped, stage_lines, open_state)
        return
    model, report, validation = hz.fit_hazard_model(
        spells, customer, visits, candidates, cutoff=origin, no_visit_block_days=args.no_visit_block_days, seed=args.seed,
        C=args.C, max_iter=args.max_iter, dose_feat=dose_feat, stage_lines=stage_lines, open_state=open_state)

    kind = "pilot" if args.pilot else "main"
    folder = unused_folder(f"{today()}_hazard_{kind}")
    folder.mkdir(parents=True)
    model.save(folder / "model")

    # in-sample diagnostics on a seeded sample of person-day rows of the used training customers
    train = spells[spells["split"] == "train"]
    feat = ph.spell_features(train, visits, customer, dose_feat)
    cand_train = candidates[candidates["spell_id"].isin(train["spell_id"])]
    sample_ids = train["customer_id"].drop_duplicates().sample(frac=min(1.0, 3000 / max(train["customer_id"].nunique(), 1)), random_state=args.seed)
    sample_spells = train[train["customer_id"].isin(sample_ids)]
    pdays = ph.build_person_days(sample_spells, feat[feat["spell_id"].isin(sample_spells["spell_id"])], cand_train,
                                 cutoff=origin, no_visit_block_days=args.no_visit_block_days, seed=args.seed, open_state=open_state).table
    matrix = model.date_pre.transform(pdays)
    prob = model.date_part.probabilities(matrix)
    weight = pdays["training_weight"].to_numpy()
    metrics = {
        "n_spells_used": report.n_spells, "n_rows_full": report.n_rows_full, "n_rows_kept": report.n_rows_kept,
        "n_label1_rows": report.n_label1, "n_columns": report.n_columns, "customers_used_share": report.customers_used_share,
        "date_iterations": report.date_iterations, "dose_iterations": report.dose_iterations, "n_dose_train_rows": report.n_dose_rows, "n_dose_train_rows_full": report.n_dose_rows_full,
        "insample_date_logloss": float(log_loss(pdays["label"], prob, sample_weight=weight, labels=[0, 1])),
        "insample_date_auc": float(roc_auc_score(pdays["label"], prob, sample_weight=weight)),
        "mean_predicted_hazard_weighted": float((prob * weight).sum() / weight.sum()),
        "mean_observed_hazard_weighted": float((pdays["label"] * weight).sum() / weight.sum()),
    }
    if len(validation):
        metrics["validation_dose_rows"] = int(len(validation))
        metrics["validation_dose_auc"] = float(roc_auc_score(validation["is_given_at_next_visit"].astype(int), validation["prob"])) if validation["is_given_at_next_visit"].nunique() > 1 else float("nan")
        metrics["validation_dose_pr_auc"] = hz.dose_pr_auc(validation["is_given_at_next_visit"].astype(int).to_numpy(), validation["prob"].to_numpy())
    pd.Series(metrics).rename("value").to_csv(folder / "metrics_train.csv", header=True, index_label="metric")
    stop_if_weekdays_differ(report.no_visit_weekday_check, folder)
    pd.DataFrame({"column": model.date_pre.column_names, "coefficient": model.date_part.coefficients}).to_csv(folder / "coefficients_date_part.csv", index=False)
    pd.DataFrame({"column": model.dose_pre.column_names, "coefficient": model.dose_part.coefficients}).to_csv(folder / "coefficients_dose_part.csv", index=False)
    if len(validation):
        thresholds, table, (held, probs) = hz.tune_thresholds(validation)
        table.assign(common_threshold=thresholds["all"]).to_csv(folder / "thresholds_by_age_group.csv", index=False)
        hz.threshold_sensitivity(held, probs, thresholds).to_csv(folder / "threshold_sensitivity.csv", index=False)
    if calendar_week is not None:
        ph.compare_with_calendar_week(calendar_week).to_csv(folder / "holiday_list_vs_calendar_week.csv", index=False)

    # predictions for the test spells (open at the origin): chain step 1
    test = spells[spells["split"] == "test"].reset_index(drop=True)
    test_feat = ph.spell_features(test, visits, customer, dose_feat)
    cand_test = candidates[candidates["spell_id"].isin(test["spell_id"])]
    waited = test["days_waited_at_origin"].fillna(0).to_numpy().astype(np.int64)
    prediction, info = model.predict_frames(test_feat, cand_test, waited, open_state=open_state)
    # customer ids in the prediction come from the spell table; one open spell per customer at the origin
    born = pd.to_datetime(customer.set_index("customer_id")["birth_date"]).reindex(test["customer_id"])
    age_group = pd.Series(groups.age_bin(born.reset_index(drop=True), origin).astype(str).to_numpy(), index=test["customer_id"].to_numpy())
    hz.write_predictions(prediction, folder, origin, 1, waited, model.thresholds, age_group)
    info["median_is_later"].rename("median_is_later").to_frame().assign(customer_id=info["customer_id"], visit_day=info["visit_day"]).to_csv(folder / "median_day_info.csv", index=False)

    settings = {
        "source": args.source, "pilot": args.pilot, "part3_folder": str(part3), "no_visit_block_days": args.no_visit_block_days, "customer_share": 1.0, "seed": args.seed, "C": args.C,
        "max_iter": args.max_iter, "solver": "lbfgs", "spline_knots": list(ph.SPLINE_KNOTS), "day_731_row": ph.DAY_731_ROW,
        "validation_share": ph.HAZARD_VALIDATION_CUSTOMER_SHARE, "origin": str(origin.date()), "train_end": str(origin.date()),
        "visits_filtered_by_known_at_origin": True, "visit_gaps_recomputed_after_filtering": True, "visits_dropped_not_known_at_origin": int(n_visits_dropped),
        "visits_known_date_used": bool(visits_known_date_used),
        "history_leak_note": ("none: visits are filtered by visit_date and entered_in_system_date at each spell start" if visits_known_date_used else
                              "training history features still use visits entered after the spell start (entered_in_system_date missing in the shared inputs); only the test side is clean"),
        "validation_seed": ph.HAZARD_VALIDATION_CUSTOMER_SEED,
        "commit": git_commit(), "seconds": round(time.time() - started, 1), "n_test_customers": int(len(test)),
        "share_spells_avg_past_delay_missing": float(dose_feat["is_past_delay_missing"].mean()),
        "n_doses_excluded_from_delay": int(dose_feat["n_delay_excluded"].sum()),
        "share_median_day_731": float(info["median_is_later"].mean()),
    }
    (folder / "settings.json").write_text(json.dumps(settings, indent=1))
    hz.write_stage_resources(stage_lines, folder / "stage_resources.csv")
    print(json.dumps({"folder": str(folder), **settings, **metrics}, indent=1, default=str))


if __name__ == "__main__":
    main()
