"""Join the predictions of a CQ-SurvFormer run back to customer ids and choose the dose thresholds (on this computer only).

Reads valid_predictions.npz and the predictions_<k>.npz of the run folder, row_map.parquet (the table that maps row_index to
customer and candidate ids) and the spells table (days_waited_at_origin, sample_weight). It chooses the dose threshold of every age
group on the validation customers with the one rule shared by every model, evaluation.select_dose_thresholds, and writes:
  <run-dir>/thresholds.json and <results-dir>/thresholds.json   the thresholds in the format of the hazard model ("all" is the common threshold; an age group that
                              uses it has no entry);
  <results-dir>/predictions/next_visit.parquet and dose_probs.parquet   data contract clauses 5.2 and 5.3, chain_step 1;
  <results-dir>/thresholds_by_age_group.csv   the table of the rule (age group, given doses, customers, threshold).
Example:
  uv run python scripts/survformer_join.py --run-dir /path/shards/runs/run --row-map /path/map/row_map.parquet \\
      --spells ../data/synthetic/processed/spells.parquet --results-dir ../experiments/results/<date>_<run_name> --origin 2025-10-31
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from schedpred import config, evaluation
from schedpred.evaluation import NextVisitPrediction

HAZARD_DAYS = 731  # hazard_001 .. hazard_731 (clause 5.2)


def candidate_table(info: pd.DataFrame, dose_prob: np.ndarray, disease_token: np.ndarray, real_slot: np.ndarray,
                    diseases: list) -> pd.DataFrame:
    """One row per real candidate slot: customer_id, row (position in ``info``), slot, candidate_id, disease, prob.

    Input: the row_map rows of the predicted rows, the probabilities [n, K], the disease token and the real-slot flag of each slot
    (both saved by scripts/survformer_train.py), and the disease names of the vocabulary (token t is diseases[t - 2]). The candidate id is
    customer_id + "#" + disease (data contract clause 3.4), so row_map does not store it. A slot whose disease is not in the
    vocabulary (token 1) stops the script: its name is not known here.
    Example: a customer "K1" with the disease token of "Flu" in slot 0 gives the candidate id "K1#Flu".
    """
    r, c = np.nonzero(real_slot)
    token = disease_token[r, c].astype(int)
    if (token < 2).any():
        raise SystemExit("a candidate has a disease that is not in the vocabulary of the shards: its name cannot be rebuilt")
    names = np.array(diseases, dtype=object)[token - 2]
    customers = info.customer_id.to_numpy()[r]
    return pd.DataFrame({"customer_id": customers, "row": r, "slot": c, "candidate_id": [f"{a}#{b}" for a, b in zip(customers, names)],
                         "disease": names, "prob": dose_prob[r, c].astype(float)})


def choose_thresholds(run_dir: Path, row_map: pd.DataFrame, spells: pd.DataFrame, diseases: list) -> tuple[dict, pd.DataFrame]:
    """Dose thresholds per age group on the validation customers, with the shared rule.

    Reads valid_predictions.npz of the run. One spell per customer is used, the earliest that ended with a visit (the evaluation
    also scores one first visit per customer). Output: (thresholds dict as in the hazard thresholds.json, the table of the rule).
    Example: an age group with 49 given doses has no entry; thresholds["all"] is its threshold.
    """
    z = np.load(run_dir / "valid_predictions.npz")
    info = row_map.loc[z["row_index"]].reset_index(drop=True)
    cand = candidate_table(info, z["dose_prob"], z["candidate_disease_token"], z["candidate_is_real_slot"], diseases)
    cand["given"] = z["candidate_is_given"][cand.row.to_numpy(), cand.slot.to_numpy()]
    done = info[z["has_visit_event"] == 1]
    first = done.groupby("customer_id").spell_id.transform("min")
    keep_rows = set(done.index[(done.spell_id == first).to_numpy()])
    cand = cand[cand.row.isin(keep_rows)]
    true_sets = cand[cand.given == 1].groupby("customer_id").disease.agg(lambda s: set(s))
    rows = info.loc[sorted(keep_rows)].drop_duplicates("customer_id")
    held = pd.DataFrame({"customer_id": rows.customer_id.to_numpy()})
    held["diseases_1"] = [true_sets.get(c, set()) for c in held.customer_id]
    held["age_bin"] = np.array(config.AGE_BIN_LABELS)[rows.age_group.to_numpy().astype(int)]
    held["sample_weight"] = spells.sample_weight.reindex(rows.spell_id.to_numpy()).fillna(1.0).to_numpy(float)
    table, common = evaluation.select_dose_thresholds(held, cand[["customer_id", "candidate_id", "disease", "prob"]])
    thresholds = {"all": float(common)}
    for r in table.itertuples():
        if not r.uses_common_threshold:
            thresholds[str(r.age_bin)] = float(r.threshold)
    return thresholds, table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--row-map", required=True, type=Path)
    ap.add_argument("--spells", required=True, type=Path)
    ap.add_argument("--results-dir", required=True, type=Path)
    ap.add_argument("--vocab", required=True, type=Path, help="vocab.json of the shard folder (the disease names)")
    ap.add_argument("--model-name", default="cq_survformer")
    ap.add_argument("--origin", required=True, help="forecast origin of the run (must equal the origin in settings.json)")
    a = ap.parse_args()
    settings = json.loads((a.run_dir / "settings.json").read_text()) if (a.run_dir / "settings.json").exists() else {}
    if settings.get("origin") and settings["origin"] != a.origin:
        raise SystemExit(f"--origin {a.origin} is not the origin of the run ({settings['origin']})")

    rm = pd.read_parquet(a.row_map).set_index("row_index")
    spells = pd.read_parquet(a.spells, columns=["spell_id", "days_waited_at_origin", "sample_weight"]).set_index("spell_id")
    diseases = json.loads(Path(a.vocab).read_text())["diseases"]
    thresholds, table = choose_thresholds(a.run_dir, rm, spells, diseases)
    (a.run_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=1))
    a.results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.results_dir / "thresholds_by_age_group.csv", index=False)
    (a.results_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=1))  # evaluation_run.py reads <run folder>/thresholds.json

    parts = [np.load(p) for p in sorted(a.run_dir.glob("predictions_*.npz"))]
    row_index = np.concatenate([p["row_index"] for p in parts])
    hazards = np.concatenate([p["hazards"] for p in parts])
    dose_prob = np.concatenate([p["dose_prob"] for p in parts])
    info = rm.loc[row_index].reset_index(drop=True)
    first = (info.candidate_chunk.to_numpy() == 0)
    age_label = np.array(config.AGE_BIN_LABELS)[info.age_group.to_numpy().astype(int)]
    thr_row = np.array([thresholds.get(g, thresholds["all"]) for g in age_label])

    pred_visit = NextVisitPrediction(customer_ids=info.customer_id.to_numpy()[first], hazards=hazards.astype(float),
                                     dose_probs=pd.DataFrame(columns=["customer_id", "candidate_id", "disease", "prob"]))
    dose = candidate_table(info, dose_prob, np.concatenate([p["candidate_disease_token"] for p in parts]),
                           np.concatenate([p["candidate_is_real_slot"] for p in parts]), diseases)
    dose["predicted"] = (dose.prob.to_numpy() >= thr_row[dose.row.to_numpy()]).astype(int)
    dose = dose.drop(columns="row")
    NextVisitPrediction(customer_ids=pred_visit.customer_ids, hazards=pred_visit.hazards, dose_probs=dose[["customer_id", "candidate_id", "disease", "prob"]])

    out = a.results_dir / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    nv = pd.DataFrame(pred_visit.hazards, columns=[f"hazard_{j:03d}" for j in range(1, HAZARD_DAYS + 1)])
    nv.insert(0, "days_waited_at_origin", spells.days_waited_at_origin.reindex(info.spell_id.to_numpy()[first]).to_numpy())
    nv.insert(0, "chain_step", 1)
    nv.insert(0, "origin", pd.Timestamp(a.origin))
    nv.insert(0, "customer_id", pred_visit.customer_ids)
    nv.insert(0, "model", a.model_name)
    nv.to_parquet(out / "next_visit.parquet", index=False)
    dose.insert(0, "chain_step", 1)
    dose.insert(0, "origin", pd.Timestamp(a.origin))
    dose.insert(0, "model", a.model_name)
    dose[["model", "customer_id", "origin", "chain_step", "candidate_id", "disease", "prob", "predicted"]].to_parquet(
        out / "dose_probs.parquet", index=False)
    print("written", out, len(nv), "customers,", len(dose), "dose rows; thresholds", thresholds)


if __name__ == "__main__":
    main()
