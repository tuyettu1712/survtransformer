"""Train CQ-SurvFormer from a shard folder and write its predictions (runs on the cluster, or on this computer for tests).

The script needs only the shard folder (made by scripts/survformer_shards.py) and the files
src/schedpred/survformer.py, survformer_data.py and survformer_training.py: no pandas, no customer ids.
Scheduled sampling (--scheduled-sampling live) runs only on the cluster: it loads the numeric provider of survformer_sampling.py
from the numeric pack (--numeric-dir, default <shards-dir>_numeric, built on the Mac by scripts/survformer_shards.py --numeric-only
and copied next to the shards) and stops with a message when the pack is missing. Teacher forcing runs load the pack too, for
the validation loss with the starting visit replaced by the model's prediction on --valid-replaced-rows fixed validation rows
(default 50,000, seed --valid-replaced-seed); the checkpoints are chosen on that loss. --valid-replaced-rows 0 turns it off
and needs no pack. --dose-choice picks the predicted doses inside sampling: sample (default, as the Monte Carlo chains of
scripts/evaluation_run.py) or threshold (--dose-threshold). A chosen row replaces up to --max-substitution-steps of its last
true visits (default 3, the chain steps the evaluation scores) one after another with the model's predictions. --origin is required and must be the origin of the shards.
Outputs, in --run-dir (default <shards-dir>/runs/<run-name>): best_date.pt (lowest valid date loss), best_dose.pt (lowest valid dose loss,
both with the replaced history when it is measured), last.pt (the checkpoint written after every epoch),
train_log.csv (one row per epoch, with seconds per phase and peak memory), settings.json, run_summary.json,
calibration_by_regimen.json, valid_predictions.npz (the dose probabilities of the validation rows, for the thresholds that
scripts/survformer_join.py chooses on this computer) and predictions_<k>.npz (row_index, hazards [n, 731] of the first row
of each test spell, dose_prob [n, 32], day). --resume continues from last.pt of the run folder. --pilot: at most 3 epochs of
300 steps. --patience sets the early stop (default 5 epochs without improvement of both heads); a value at least
--epochs turns it off, so a scheduled sampling run goes through its whole epsilon schedule. Example:
  python scripts/survformer_train.py --shards-dir /path/shards --origin 2025-10-31 --device cuda --size medium
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from schedpred import survformer as sf
from schedpred import survformer_data as sd
from schedpred import survformer_training as st


def pick_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but not available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("mps requested but not available")
    return torch.device(name)


def run_metadata(args, manifest: dict) -> dict:
    """What a reader needs to repeat the run, added to settings.json.

    Input: the parsed arguments and the shard manifest. Output: a dict with the code commit (from --code-commit, else
    from git when the code folder is a repository, else "not recorded"), the shard folder name, the origin date, the
    sample name (from --sample, else "not recorded"), the seed and the training mode.
    Example: {"code_commit": "69cca5f", "shards": "pilot_20000_v2", "origin": "2025-10-31",
    "sample": "part3_sample_20000", "seed": 42, "mode": "teacher forcing"}.
    """
    commit = args.code_commit
    if not commit:
        try:
            commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parent,
                                    capture_output=True, text=True, check=True).stdout.strip()
            dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                   cwd=Path(__file__).resolve().parent, capture_output=True, text=True).stdout.strip()
            commit += " (with uncommitted changes)" if dirty else ""
        except (OSError, subprocess.CalledProcessError):
            commit = "not recorded"
    return {"code_commit": commit, "shards": Path(args.shards_dir).resolve().name, "origin": manifest["origin"],
            "sample": args.sample or "not recorded", "seed": args.seed, "pilot": args.pilot,
            "mode": "teacher forcing" if args.scheduled_sampling == "off" else "scheduled sampling (live)"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards-dir", required=True, type=Path)
    ap.add_argument("--device", default="cpu", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--size", default="medium", choices=list(sf.SIZES))
    ap.add_argument("--encoder", default="transformer", choices=["transformer", "gru"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-steps", type=int, default=None, help="steps per epoch (default: all; pilot: 300)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", default="run")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--scheduled-sampling", default="off", choices=["off", "live"])
    ap.add_argument("--epsilon-k", type=float, default=None, help="default: total steps / 12")
    ap.add_argument("--numeric-dir", type=Path, default=None,
                    help="numeric pack of --scheduled-sampling live (default: <shards-dir>_numeric)")
    ap.add_argument("--origin", required=True, help="forecast origin of the shards (must equal the origin in manifest.json)")
    ap.add_argument("--resume", action="store_true", help="continue from last.pt of the run folder when it exists")
    ap.add_argument("--stop-after-epoch", type=int, default=None,
                    help="end this job after that epoch (to try --resume); not a setting of the run")
    ap.add_argument("--code-commit", default=None, help="commit of the code, when the folder is not a git repository")
    ap.add_argument("--sample", default=None, help="name of the customer sample the shards were built from")
    ap.add_argument("--no-predict", action="store_true")
    ap.add_argument("--skip-train", action="store_true", help="use the best checkpoints of --run-dir and only predict")
    ap.add_argument("--patience", type=int, default=5,
                    help="stop when both heads have not improved for this many epochs; a value at least --epochs turns it off")
    ap.add_argument("--valid-replaced-rows", type=int, default=50000,
                    help="validation rows measured with the starting visit replaced by the prediction (0: off, no numeric pack)")
    ap.add_argument("--valid-replaced-seed", type=int, default=13, help="seed of those rows and of their predictions")
    ap.add_argument("--dose-choice", default="sample", choices=["sample", "threshold"],
                    help="predicted doses inside sampling: drawn per dose as the Monte Carlo chains, or at a threshold")
    ap.add_argument("--dose-threshold", type=float, default=0.5, help="threshold of --dose-choice threshold")
    ap.add_argument("--max-substitution-steps", type=int, default=3, choices=[1, 2, 3],
                    help="true visits replaced at most in one row by the model's predictions, one after another")
    ap.add_argument("--lr-schedule", default="constant", choices=["constant", "cosine"],
                    help="learning rate after the warm-up: constant, or cosine decay to 10%% of the peak at the last step")
    args = ap.parse_args()

    device = pick_device(args.device)
    arrays, manifest, vocab, calendar = sd.load_shards(args.shards_dir)
    run_dir = args.run_dir or args.shards_dir / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    v = manifest["vocab_sizes"]
    cfg = sf.SurvFormerConfig(**sf.SIZES[args.size], encoder=args.encoder, n_diseases=v["diseases"],
                              n_products=v["products"], n_regimens=v["regimens"], n_gap_tokens=manifest["n_gap_tokens"],
                              n_calendar=manifest["calendar_features"])
    torch.manual_seed(args.seed)
    model = sf.SurvFormer(cfg, calendar).to(device)
    settings = st.TrainSettings(epochs=3 if args.pilot else args.epochs, batch_size=args.batch_size,
                                max_steps_per_epoch=args.max_steps or (300 if args.pilot else None), seed=args.seed,
                                scheduled_sampling=args.scheduled_sampling, epsilon_k=args.epsilon_k,
                                lr_schedule=args.lr_schedule, patience=args.patience, dose_choice=args.dose_choice,
                                dose_threshold=args.dose_threshold, valid_replaced_rows=args.valid_replaced_rows,
                                valid_replaced_seed=args.valid_replaced_seed,
                                max_substitution_steps=args.max_substitution_steps)
    if args.origin != manifest["origin"]:
        raise SystemExit(f"--origin {args.origin} is not the origin of the shards ({manifest['origin']})")
    provider = None
    if (args.scheduled_sampling == "live" or args.valid_replaced_rows > 0) and not args.skip_train:
        from schedpred import survformer_sampling as ss

        numeric_dir = args.numeric_dir or args.shards_dir.with_name(args.shards_dir.name + "_numeric")
        if not (numeric_dir / "numeric_states.npz").exists():
            raise SystemExit(f"scheduled sampling and the replaced-history validation need the numeric pack in {numeric_dir} "
                             "(built on the Mac by scripts/survformer_shards.py --numeric-only and copied to the cluster next "
                             "to the shards); --valid-replaced-rows 0 trains with teacher forcing without it")
        provider = ss.load_provider(numeric_dir, arrays, manifest, vocab)
        split = arrays["split_code"]
        print(f"numeric pack {numeric_dir.name}: {len(provider.pack['row_index'])} states, rows that can be substituted: "
              f"{int((provider.is_substitutable & (split == 0)).sum())} training, {int((provider.is_substitutable & (split == 1)).sum())} validation")
    print(f"device {device}, parameters {sf.count_parameters(model)}, rows {manifest['stats']['rows']}, pilot {args.pilot}")
    t0 = time.time()
    history = [] if args.skip_train else st.train(model, arrays, settings, run_dir, device, provider, resume=args.resume,
                                                     stop_after_epoch=args.stop_after_epoch)
    if args.skip_train:
        print("training skipped: using the best checkpoints of", run_dir)
    peak = st.peak_memory_mib(device)
    summary = {"parameters": sf.count_parameters(model), "device": str(device), "size": args.size, "encoder": args.encoder,
               "pilot": args.pilot, "train_seconds_this_session": round(time.time() - t0, 1), "epochs_run": len(history),
               "scheduled_sampling": args.scheduled_sampling, "resume": bool(args.resume),
               "seconds_per_epoch": [h["seconds"] for h in history], "steps_per_epoch": [h["steps"] for h in history],
               "seconds_by_phase": {k: round(sum(h[f"seconds_{k}"] for h in history), 1) for k in ("batch", "sampling", "step", "valid")},
               "seconds_per_step": round(sum(h["seconds_step"] + h["seconds_batch"] + h["seconds_sampling"] for h in history)
                                         / max(1, sum(h["steps"] for h in history)), 4),
               "best_date_epoch": json.loads((run_dir / "settings.json").read_text())["best_date_epoch"] if history else None,
               "best_dose_epoch": json.loads((run_dir / "settings.json").read_text())["best_dose_epoch"] if history else None,
               "lr_schedule": args.lr_schedule, **peak, "rows": {k: int(len(x)) for k, x in sd.split_rows(arrays).items()}}
    if history:
        (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=1))
        settings_file = run_dir / "settings.json"
        settings_file.write_text(json.dumps({**run_metadata(args, manifest), **json.loads(settings_file.read_text())},
                                            indent=1))
    if args.no_predict:
        return
    model, dose_model = st.load_run_models(run_dir, calendar, device)
    dose_model = None if dose_model is model else dose_model
    parts = sd.split_rows(arrays)
    valid = parts["valid"]
    _, probs_valid, day_valid = st.predict_rows(model, arrays, valid, device, dose_model=dose_model)
    # the validation dose probabilities use the median day; scripts/survformer_join.py chooses the thresholds on them
    np.savez_compressed(run_dir / "valid_predictions.npz", row_index=arrays["row_index"][valid], dose_prob=probs_valid,
                        day=day_valid.astype(np.int16), candidate_is_given=arrays["candidate_is_given"][valid],
                        candidate_disease_token=arrays["candidate_disease_token"][valid],
                        candidate_is_real_slot=arrays["candidate_is_real_slot"][valid], age_group=arrays["age_group"][valid],
                        has_visit_event=arrays["has_visit_event"][valid])
    cal = st.calibration_by_regimen(arrays, probs_valid, valid, vocab.get("regimens"))
    (run_dir / "calibration_by_regimen.json").write_text(json.dumps({str(k): v for k, v in cal.items()}, indent=1))
    test = parts["test"]
    for k, lo in enumerate(range(0, len(test), sd.SHARD_ROWS)):
        rows = test[lo:lo + sd.SHARD_ROWS]
        hz, pr, day = st.predict_rows(model, arrays, rows, device, dose_model=dose_model)
        first = arrays["candidate_chunk"][rows] == 0  # the hazards are the same in every chunk of a spell: keep one copy
        np.savez_compressed(run_dir / f"predictions_{k:03d}.npz", row_index=arrays["row_index"][rows], hazards=hz[first],
                            dose_prob=pr, day=day.astype(np.int16), candidate_disease_token=arrays["candidate_disease_token"][rows],
                            candidate_is_real_slot=arrays["candidate_is_real_slot"][rows])
    print("done:", run_dir)


if __name__ == "__main__":
    main()
