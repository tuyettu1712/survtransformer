"""Training, scheduled sampling, checkpoints and prediction of CQ-SurvFormer.

This file imports only torch and numpy at the top, so it runs on the cluster from the shard folder alone. The functions
that need pandas or the part 2 tables (``predict_next`` and ``SurvFormerPredictor`` for customer states) import them inside
the function and run only on this computer.

* ``train``: the training loop (loss = survival loss + plain binary cross-entropy of the dose head, no class weights,
  AdamW, warm-up, gradient clipping, early stopping on the validation customers). After every epoch it writes ``last.pt`` (a
  checkpoint) and one more row of ``train_log.csv``; with ``resume=True`` it continues from ``last.pt``, so a job that
  hits the time limit of the cluster can be submitted again;
* scheduled sampling (report section "Valid-Substitution Scheduled Sampling"): the last 1 to 3 real past visits of a row
  are replaced, one after another, by the model's own predicted visits with probability 1 - epsilon (a predicted visit on or
  after the next true visit takes the first true visit after it as the target), where epsilon = k / (k + exp(I / k)) falls
  with the training iteration I and k = total steps / 12. ``off`` is teacher forcing (epsilon 1, always the true visit);
  ``live`` needs a provider (the numeric one of survformer_sampling.py, which runs on the cluster);
* ``predict_rows``: hazards and dose probabilities of rows of the shards;
* ``predict_next`` and ``SurvFormerPredictor``: the interface of the data contract (clause 5.5) for customer states.
The dose thresholds are not chosen here: scripts/survformer_join.py applies the shared rule on this computer.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import resource
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch

from schedpred import survformer as sf
from schedpred.survformer_data import gather_rows, split_rows, to_tensors

DEFAULT_EPSILON_K = 5000  # only the example values of inverse_sigmoid_epsilon; a run uses epsilon_scale(total steps)
EPSILON_STEPS_PER_K = 12  # k = total steps / 12: the decay of epsilon follows the length of the run


@dataclass
class TrainSettings:
    """Settings of a training run. Example: the main run is 30 epochs of batch 512; the pilot at 50,000 customers has
    about 229 steps per epoch, so 6,870 steps and k = 572.

    epsilon_k None means k = total steps / 12 (written to settings.json); a number overrides it.
    """

    epochs: int = 30
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-2
    warmup_steps: int = 200
    clip: float = 1.0
    patience: int = 5
    seed: int = 42
    max_steps_per_epoch: int | None = None
    scheduled_sampling: str = "off"  # off (teacher forcing) or live
    epsilon_k: float | None = None
    dose_choice: str = "sample"  # how scheduled sampling picks the predicted doses: sample (as the Monte Carlo chains) or threshold
    dose_threshold: float = 0.5  # the threshold of dose_choice "threshold"
    valid_replaced_rows: int = 50000  # validation rows whose starting visit is replaced by the model's prediction (0: none)
    valid_replaced_seed: int = 13  # seed of the choice of those rows and of the predictions, the same in every epoch
    max_substitution_steps: int = 3  # true visits replaced at most in one row (the chain steps the evaluation scores)
    lr_schedule: str = "constant"  # constant (after the warm-up) or cosine (decays to 10% of the peak at the last step)


def epsilon_scale(total_steps: int) -> float:
    """The scale k of the epsilon schedule: total steps / 12, at least 1. Example: 6,870 steps -> 572.5; 68,600 -> 5,717."""
    return max(1.0, total_steps / EPSILON_STEPS_PER_K)


def inverse_sigmoid_epsilon(iteration: int, k: float = DEFAULT_EPSILON_K) -> float:
    """Chance of feeding the true past visit at a training iteration: epsilon = k / (k + exp(I / k)).

    Example: k = 5000: I = 0 -> 0.9998; I = 42,000 -> 0.53; I = 60,000 -> 0.03. With k = total steps / 12 the exponent I / k
    always ends at 12, so epsilon is near zero at the end of every run, but its value depends on k: 6,870 steps (k = 572.5):
    I = 3,435 -> 0.59, I = 6,870 -> 0.004; 68,600 steps (k = 5,717): I = 34,300 -> 0.93, I = 68,600 -> 0.034.
    """
    return k / (k + math.exp(min(iteration / k, 700.0)))


def epsilon_curve(total_steps: int, points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Steps and epsilon of a run of ``total_steps`` steps with k = total steps / 12, for the review notebook.

    Output: (steps, epsilon), ``points`` values from step 0 to the last step. Example: 6,870 steps -> epsilon 0.5 at step 3,636.
    """
    k = epsilon_scale(total_steps)
    steps = np.linspace(0, total_steps, points)
    return steps, np.array([inverse_sigmoid_epsilon(int(i), k) for i in steps])


def share_of_training_at_half(total_steps: int) -> float:
    """Share of the training steps after which epsilon falls to 0.5: epsilon = 0.5 when exp(I / k) = k, so I = k ln k.

    Example: 6,870 steps (k = 572.5) -> 0.529 (about 53%); 68,600 steps (k = 5,717) -> 0.721 (about 72%).
    """
    k = epsilon_scale(total_steps)
    return float(k * math.log(k) / total_steps)


def sample_visit_day(hazards: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Draw the day of the next visit from daily hazards [B, 731] (probabilities).

    The day is the first j where the chance of a visit by day j, 1 - prod(1 - h), reaches a uniform random number.
    Output: day [B], 731 meaning "later than 730 days". Example: constant hazard 0.01 -> mean day about 100.
    """
    h = hazards[:, :-1].clamp(0, 1 - 1e-7)
    cdf = 1 - torch.exp(torch.cumsum(torch.log1p(-h), dim=1))
    u = torch.rand(h.shape[0], 1, device=h.device, generator=generator)
    return (cdf < u).sum(1) + 1


SERIES_IN_PROGRESS_CODE = 1  # candidate_kind_code of series_in_progress (survformer_sequence.CANDIDATE_KIND_CODES)


def dose_groups(is_real: np.ndarray, kind_code: np.ndarray, regimen_token: np.ndarray, product_token: np.ndarray,
                dose_number: np.ndarray) -> list[np.ndarray]:
    """The candidate slots of one row grouped into doses, in the order of evaluation_chain._pick_doses.

    Input: the candidate arrays of one row (real slot flag, kind code, regimen, product and dose number tokens). Diseases of a
    series in progress with the same (regimen, product, dose number) are one dose (a 6-in-1 vial); the other diseases with
    the same product are one dose; a disease without a known product (token 0 or 1) is a dose of its own. Output: the slot
    positions of each dose: series doses first, then product doses, then single diseases, each in the order of its first slot.
    The evaluation groups series diseases by their reference dose, which the shards do not hold; on the 500,000-customer
    sample no row has two reference doses with the same (regimen, product, dose number), nor one split over two.
    Example: slots 0-2 of one 6-in-1 dose in progress, slot 3 a new flu disease of product 9 -> [[0, 1, 2], [3]].
    """
    series, product, single = {}, {}, []
    for j in np.where(is_real)[0]:
        if kind_code[j] == SERIES_IN_PROGRESS_CODE:
            series.setdefault((int(regimen_token[j]), int(product_token[j]), int(dose_number[j])), []).append(j)
        elif product_token[j] > 1:
            product.setdefault(int(product_token[j]), []).append(j)
        else:
            single.append([j])
    return [np.array(g) for g in (*series.values(), *product.values(), *single)]


def pick_dose_slots(probs: np.ndarray, groups: list[np.ndarray], rng: np.random.Generator, dose_choice: str = "sample",
                    threshold: float = 0.5) -> np.ndarray:
    """Slots given at a predicted visit, chosen like the Monte Carlo chains of the evaluation (evaluation_chain._pick_doses).

    Input: the dose probability of each slot, the doses of ``dose_groups``, a random generator, dose_choice "sample" (each dose
    is drawn once with the mean probability of its diseases, so a combination dose is given whole or not at all) or
    "threshold" (the diseases with probability at or above ``threshold``). A visit gives at least one dose: when nothing is
    chosen the most likely dose (or disease) is taken. Output: the chosen slot positions, sorted.
    Example: one dose of two diseases with probabilities 0.9 and 0.5 is given with probability 0.7, both slots or none.
    """
    if not groups:
        return np.zeros(0, dtype=np.int64)
    if dose_choice == "threshold":
        slots = np.concatenate(groups)
        chosen = slots[probs[slots] >= threshold]
        return np.sort(chosen) if len(chosen) else slots[[int(np.argmax(probs[slots]))]]
    mean = np.array([probs[g].mean() for g in groups])
    drawn = rng.random(len(groups)) < mean
    keep = [g for g, d in zip(groups, drawn) if d] or [groups[int(np.argmax(mean))]]
    return np.sort(np.concatenate(keep))


def _count(provider, name: str) -> None:
    counts = getattr(provider, "counts", None)
    if counts is not None:
        counts[name] = counts.get(name, 0) + 1


def _predict_step(model: sf.SurvFormer, inputs: dict, device, generator: torch.Generator | None) -> tuple[np.ndarray, np.ndarray]:
    """Predicted day (1 to 731, 731 = no visit within 730 days) and dose probabilities [n, slots] (-1 on padded slots) of rows."""
    batch = to_tensors(inputs, device)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        h = model.encoder(batch)
        hazards = torch.sigmoid(model.hazard(h[:, -1]))
        day = sample_visit_day(hazards, generator).clamp(max=731)
        probs = torch.sigmoid(model.dose(batch, h, day.clamp(max=730)))
    model.train(was_training)
    probs = probs.masked_fill(~batch["candidate_is_real_slot"], -1.0)
    return day.cpu().numpy(), probs.cpu().numpy()


def scheduled_sampling_batch(model: sf.SurvFormer, arrays: dict, rows: np.ndarray, batch_np: dict, provider,
                             epsilon: float, rng: np.random.Generator, device, threshold: float = 0.5,
                             dose_choice: str = "sample", generator: torch.Generator | None = None,
                             max_steps: int = 3) -> tuple[dict, int]:
    """Replace the last true visits of some rows of a batch by the model's own predicted visits.

    Input: the model, the full arrays, the row positions of the batch, the gathered numpy batch (changed in place), the
    provider (survformer_sampling.NumericProvider: ``max_steps``, ``anchor``, ``start``, ``row_inputs``, ``advance``,
    ``finish``), epsilon (the chance of keeping the true visits), a random generator, the dose threshold and dose choice of
    ``pick_dose_slots``, an optional torch generator for the predicted days (None: the global one) and the largest number of
    visits replaced in one row. Each row is chosen with chance 1 - epsilon; a chosen row replaces k of its true visits, k
    drawn evenly from 1 to the smaller of ``max_steps`` and what the row allows. Starting from the state of the spell k
    visits back, the model predicts the next visit (day and doses), the provider moves the state forward and encodes the new
    spell, and the model predicts again from it, k times; the row is then rebuilt with the labels of the first true visit
    after the last predicted day. A row keeps its true visits when a predicted day is later than 730 days, no predicted dose
    is a candidate, or the data of the customer ends before the last predicted day; the refusals are counted in
    ``provider.counts``. The model is left in the mode (training or evaluation) it had.
    Output: the batch and the number of rows replaced. Example: epsilon 1 -> 0 rows replaced.
    """
    pick = rng.random(len(rows)) > epsilon
    can = np.array([provider.can_substitute(int(r)) for r in rows]) if pick.any() else np.zeros(len(rows), bool)
    chosen = np.where(pick & can)[0]
    if len(chosen) == 0:
        return batch_np, 0
    limit = np.minimum(np.array([int(provider.max_steps[int(rows[c])]) for c in chosen]), max_steps)
    k = rng.integers(1, limit + 1)
    anchors = np.array([provider.anchor(int(rows[c]), int(kc)) for c, kc in zip(chosen, k)])
    inputs = gather_rows(arrays, anchors)
    states = [provider.start(int(x)) for x in anchors]
    alive = np.ones(len(chosen), bool)
    changed = set()
    for step in range(1, int(k.max()) + 1):
        act = np.where(alive & (k >= step))[0]
        if len(act) == 0:
            break
        day, probs = _predict_step(model, {name: v[act] for name, v in inputs.items()}, device, generator)
        for i, j in enumerate(act):
            if day[i] > 730:
                _count(provider, "refused_after_730_days")
                alive[j] = False
                continue
            groups = dose_groups(inputs["candidate_is_real_slot"][j], inputs["candidate_kind_code"][j],
                                 inputs["candidate_regimen_token"][j], inputs["candidate_product_token"][j],
                                 inputs["candidate_dose_number"][j])
            slots = pick_dose_slots(probs[i], groups, rng, dose_choice, threshold)
            res = provider.advance(states[j], {name: v[j] for name, v in inputs.items()}, int(day[i]), slots)
            if res is None:
                alive[j] = False
                continue
            states[j], out = res
            for name, value in out.items():
                inputs[name][j] = value
            changed.update(out)
    done = 0
    for j in np.where(alive)[0]:
        pos = int(chosen[j])
        encoded = {name: inputs[name][j] for name in changed}
        labels = provider.finish(int(rows[pos]), encoded, int(k[j]))
        if labels is None:
            continue
        for name, value in {**encoded, **labels}.items():
            batch_np[name][pos] = value
        done += 1
    return batch_np, done


def _losses(model, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Survival loss and plain dose loss of a batch of tensors (teacher forcing on the day)."""
    hazard_logits, dose_logits = model(batch, day=batch["duration_days"].clamp(1, sf.N_DAYS - 1))
    date = sf.discrete_survival_loss(hazard_logits, batch["duration_days"], batch["has_visit_event"],
                                     batch["days_before_training_start"])
    dose = sf.dose_loss(dose_logits, batch["candidate_is_given"], batch["candidate_is_real_slot"], batch["has_visit_event"].float())
    return date, dose


@torch.no_grad()
def evaluate_loss(model, arrays: dict, rows: np.ndarray, device, batch_size: int) -> tuple[float, float]:
    """Mean survival loss and dose loss over rows (validation). Returns (date_loss, dose_loss)."""
    model.eval()
    d_sum = s_sum = n = 0
    for lo in range(0, len(rows), batch_size):
        r = rows[lo:lo + batch_size]
        date, dose = _losses(model, to_tensors(gather_rows(arrays, r), device))
        d_sum += float(date) * len(r)
        s_sum += float(dose) * len(r)
        n += len(r)
    return d_sum / max(1, n), s_sum / max(1, n)


def replaced_valid_rows(arrays: dict, provider, n_rows: int, seed: int) -> np.ndarray:
    """A fixed random subset of the validation rows the provider can substitute (the rows of the replaced-history loss).

    Input: the arrays, the provider, the number of rows (all eligible rows when there are fewer) and the seed. Output: the
    sorted row positions; the same arrays, size and seed give the same rows in every epoch and every run.
    Example: 209,074 validation rows, of which 150,000 can be substituted, n_rows 50,000 -> 50,000 rows.
    """
    valid = np.where(arrays["split_code"] == 1)[0]
    eligible = valid[[provider.can_substitute(int(r)) for r in valid]] if len(valid) else valid
    if n_rows <= 0 or len(eligible) == 0:
        return eligible[:0]
    pick = np.random.default_rng(seed).choice(len(eligible), size=min(n_rows, len(eligible)), replace=False)
    return np.sort(eligible[pick])


@torch.no_grad()
def evaluate_replaced_loss(model, arrays: dict, rows: np.ndarray, provider, device, settings: TrainSettings) -> tuple[float, float, dict]:
    """Validation loss with every row's starting visit replaced by the model's prediction (scheduled sampling at epsilon 0).

    Input: the model, the arrays, the rows of ``replaced_valid_rows``, the provider, the device and the settings (batch size,
    dose choice and threshold, ``valid_replaced_seed``). The predicted days and doses use generators seeded with
    ``valid_replaced_seed`` in every epoch, so epochs differ only by the model. A row whose prediction is refused (on or after
    the next true visit, later than 730 days, no known dose) keeps its true visit and stays in the loss.
    Output: (date_loss, dose_loss, counts): the counts are ``provider.take_counts()`` after the rows, so the caller takes the
    counts of the training steps before. Example: 50,000 rows -> counts {"substituted": 46,000, ...} (illustrative).
    """
    model.eval()
    rng = np.random.default_rng(settings.valid_replaced_seed)
    generator = torch.Generator(device=torch.device(device)).manual_seed(settings.valid_replaced_seed)
    d_sum = s_sum = n = 0
    for lo in range(0, len(rows), settings.batch_size):
        r = rows[lo:lo + settings.batch_size]
        batch_np, _ = scheduled_sampling_batch(model, arrays, r, gather_rows(arrays, r), provider, 0.0, rng, device,
                                               settings.dose_threshold, settings.dose_choice, generator,
                                               settings.max_substitution_steps)
        date, dose = _losses(model, to_tensors(batch_np, device))
        d_sum += float(date) * len(r)
        s_sum += float(dose) * len(r)
        n += len(r)
    counts = provider.take_counts() if hasattr(provider, "take_counts") else {}
    return d_sum / max(1, n), s_sum / max(1, n), counts


# ---------------------------------------------------------------------------------------------
# Time and memory of a run, checkpoints
# ---------------------------------------------------------------------------------------------
def _clock(device) -> float:
    """Seconds now; on a GPU the queue is emptied first, so the time of a phase is its own."""
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    return time.perf_counter()


def peak_memory_mib(device) -> dict:
    """Peak memory of the process so far, in MiB: gpu_peak_mib (torch.cuda.max_memory_allocated, 0 without a GPU) and
    rss_peak_mib (ru_maxrss: bytes on macOS, kilobytes on Linux). Example: {"gpu_peak_mib": 1241.0, "rss_peak_mib": 2310.5}."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mib = rss / 2**20 if sys.platform == "darwin" else rss / 2**10
    gpu = torch.cuda.max_memory_allocated(device) / 2**20 if str(device).startswith("cuda") else 0.0
    return {"gpu_peak_mib": round(gpu, 1), "rss_peak_mib": round(rss_mib, 1)}


def random_states(rng: np.random.Generator) -> dict:
    """The random states a resumed run needs: python, numpy (the generator of the training), torch cpu and every cuda device."""
    return {"python": random.getstate(), "numpy": rng.bit_generator.state, "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_random_states(states: dict, rng: np.random.Generator) -> None:
    """Put the random states of ``random_states`` back (the numpy generator is changed in place)."""
    random.setstate(states["python"])
    rng.bit_generator.state = states["numpy"]
    torch.set_rng_state(states["torch_cpu"].cpu())
    if states.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in states["torch_cuda"]])


def save_checkpoint(path: Path, payload: dict) -> None:
    """Write a checkpoint to a temporary file in the same folder and rename it, so a job killed during the write leaves the
    previous good checkpoint. Input: the path (last.pt) and the dict to save. Example: save_checkpoint(run_dir / "last.pt", {...})."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path) -> dict:
    """Read a checkpoint written by ``save_checkpoint`` (on the cpu; the caller moves the states)."""
    return torch.load(path, map_location="cpu", weights_only=False)


def _write_log(path: Path, history: list[dict]) -> None:
    """Rewrite train_log.csv from the history, through a temporary file (one row per epoch)."""
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    os.replace(tmp, path)


def train(model: sf.SurvFormer, arrays: dict, settings: TrainSettings, run_dir: Path, device, provider=None, log=print,
          resume: bool = False, stop_after_epoch: int | None = None) -> list[dict]:
    """Train the model and write best_date.pt, best_dose.pt, last.pt, train_log.csv and settings.json in ``run_dir``. Returns the log.

    Input: the model on ``device``, the arrays of all shards, the settings, the output folder, the numeric provider (needed for
    ``scheduled_sampling="live"``; with teacher forcing it is used only for the validation below), ``resume`` (continue from
    last.pt of ``run_dir`` if it exists), ``stop_after_epoch`` (end this call after that epoch, like a job that reached its
    time limit; it is not a setting, so a later call with ``resume=True`` continues the same run).
    Each epoch: shuffle the training rows, steps of ``batch_size`` rows; with live scheduled sampling the batch is
    first changed by ``scheduled_sampling_batch`` using epsilon of the current iteration. The validation loss is evaluated with the
    true visits on all validation rows and, with a provider, also with the starting visit replaced by the model's prediction
    on the rows of ``replaced_valid_rows`` (``evaluate_replaced_loss``). The checkpoints are chosen on the replaced-history
    losses when they exist, because a model is used on its own predicted visits (the chains of the evaluation); otherwise on the
    true-history losses (settings.json, key checkpoint_loss). train_log.csv keeps both, and the counts of substituted and
    refused rows of the training steps (train_*) and of the replaced validation (valid_replaced_*).
    Then, in this order: best_date.pt if the chosen validation date loss improved, best_dose.pt if the chosen validation dose loss
    improved (each head has its own best and its own patience counter), last.pt (weights, optimizer, scheduler, epoch, step, history,
    both bests and both counters, random states, settings), the row of train_log.csv, the log line. The run stops when both
    counters reached ``patience`` (the old rule stopped on the sum of the two losses). A resumed run
    refuses a checkpoint written with other settings. A loss that is not finite stops the run with an error that names the step.
    Example: 6,900 training rows, batch 512 -> 14 steps per epoch; a job stopped after epoch 7 and run again with resume=True
    continues at epoch 8 and ends with the same weights as a run without a stop.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    live = settings.scheduled_sampling == "live"
    if live and provider is None:
        raise ValueError("scheduled_sampling='live' needs a provider (the numeric one of survformer_sampling.py, on the cluster)")
    parts = split_rows(arrays)
    train_rows, valid_rows = parts["train"], parts["valid"]
    steps_per_epoch = int(math.ceil(len(train_rows) / settings.batch_size))
    if settings.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, settings.max_steps_per_epoch)
    total_steps = steps_per_epoch * settings.epochs
    k = settings.epsilon_k if settings.epsilon_k is not None else epsilon_scale(total_steps)
    replaced = provider is not None and settings.valid_replaced_rows > 0
    replaced_rows = replaced_valid_rows(arrays, provider, settings.valid_replaced_rows, settings.valid_replaced_seed) \
        if replaced else np.zeros(0, dtype=np.int64)
    replaced = replaced and len(replaced_rows) > 0
    resolved = {**asdict(settings), "epsilon_k": k, "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
                "class_weights": "none", "encoder": model.cfg.encoder, "valid_replaced_rows_used": int(len(replaced_rows)),
                "checkpoint_loss": "replaced_history" if replaced else "true_history"}
    torch.manual_seed(settings.seed)
    rng = np.random.default_rng(settings.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: sf.lr_scale(s, settings.warmup_steps, total_steps, settings.lr_schedule))
    history, step, epoch0, finished, resumed_at = [], 0, 0, False, []
    # two bests: the epoch with the lowest valid date loss and the epoch with the lowest valid dose loss, each with its own counter
    best = {"date": float("inf"), "dose": float("inf")}
    bad = {"date": 0, "dose": 0}
    best_epoch = {"date": 0, "dose": 0}
    last = run_dir / "last.pt"
    if resume and last.exists():
        ck = load_checkpoint(last)
        if ck["settings"] != resolved:
            diff = sorted(key for key in resolved if ck["settings"].get(key) != resolved[key])
            raise ValueError(f"last.pt was written with other settings ({diff}); remove it or use the same settings")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        history, step, epoch0, finished = ck["history"], ck["step"], ck["epoch"], ck["finished"]
        best, bad, best_epoch = dict(ck["best"]), dict(ck["bad"]), dict(ck["best_epoch"])
        resumed_at = list(ck.get("resumed_at", [])) + [epoch0]
        restore_random_states(ck["random"], rng)
        log(f"resumed from {last.name} after epoch {epoch0} (step {step})")
    log(f"scheduled sampling: {'live (epsilon k=%g)' % k if live else 'OFF: teacher forcing, always the true visit'}; "
        f"{steps_per_epoch} steps per epoch, {total_steps} steps in all")
    for epoch in range(epoch0 + 1, settings.epochs + 1):
        if finished:
            break
        t0 = _clock(device)
        model.train()
        order = rng.permutation(train_rows)
        phase = {"batch": 0.0, "sampling": 0.0, "step": 0.0}
        tot = {"date": 0.0, "dose": 0.0, "n": 0, "replaced": 0}
        for s in range(steps_per_epoch):
            t1 = _clock(device)
            rows = order[s * settings.batch_size:(s + 1) * settings.batch_size]
            batch_np = gather_rows(arrays, rows)
            t2 = _clock(device)
            if live:
                batch_np, n_rep = scheduled_sampling_batch(model, arrays, rows, batch_np, provider,
                                                           inverse_sigmoid_epsilon(step, k), rng, device, settings.dose_threshold,
                                                           settings.dose_choice, max_steps=settings.max_substitution_steps)
                tot["replaced"] += n_rep
            t3 = _clock(device)
            batch = to_tensors(batch_np, device)
            date, dose = _losses(model, batch)
            loss = date + dose  # the plain sum of the two losses
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss is not finite at step {step} (epoch {epoch}): date {float(date.detach())}, dose {float(dose.detach())}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings.clip)
            opt.step()
            sched.step()
            step += 1
            tot["date"] += float(date.detach()) * len(rows)
            tot["dose"] += float(dose.detach()) * len(rows)
            tot["n"] += len(rows)
            t4 = _clock(device)
            phase["batch"] += t2 - t1
            phase["sampling"] += t3 - t2
            phase["step"] += t4 - t3
        train_counts = provider.take_counts() if live and hasattr(provider, "take_counts") else {}
        t5 = _clock(device)
        v_date, v_dose = evaluate_loss(model, arrays, valid_rows, device, settings.batch_size) if len(valid_rows) else (float("nan"),) * 2
        t6 = _clock(device)
        extra = {}
        if replaced:
            r_date, r_dose, r_counts = evaluate_replaced_loss(model, arrays, replaced_rows, provider, device, settings)
            extra = {"valid_replaced_date_loss": r_date, "valid_replaced_dose_loss": r_dose,
                     "seconds_valid_replaced": round(_clock(device) - t6, 2),
                     **{f"valid_replaced_{name}": v for name, v in r_counts.items()}}
        extra.update({f"train_{name}": v for name, v in train_counts.items()})
        t6 = _clock(device)
        rec = {"epoch": epoch, "steps": steps_per_epoch, "global_step": step, "seconds": round(t6 - t0, 2),
               "seconds_batch": round(phase["batch"], 2), "seconds_sampling": round(phase["sampling"], 2),
               "seconds_step": round(phase["step"], 2), "seconds_valid": round(t6 - t5, 2),
               "train_date_loss": tot["date"] / max(1, tot["n"]), "train_dose_loss": tot["dose"] / max(1, tot["n"]),
               "valid_date_loss": v_date, "valid_dose_loss": v_dose, "rows_replaced": tot["replaced"],
               "scheduled_sampling": settings.scheduled_sampling, "epsilon_end": inverse_sigmoid_epsilon(step, k) if live else 1.0,
               "learning_rate": opt.param_groups[0]["lr"], **extra, **peak_memory_mib(device)}
        history.append(rec)
        chosen = (extra["valid_replaced_date_loss"], extra["valid_replaced_dose_loss"]) if replaced else (v_date, v_dose)
        for head, value in zip(("date", "dose"), chosen):
            if not (value == value):  # no validation rows: keep the last epoch of each head
                value = -epoch
            if value < best[head]:
                best[head], bad[head], best_epoch[head] = value, 0, epoch
                torch.save({"model": model.state_dict(), "config": model.cfg.to_dict(), "epoch": epoch}, run_dir / f"best_{head}.pt")
            else:
                bad[head] += 1
        stop = min(bad.values()) >= settings.patience  # stop when BOTH heads have not improved for ``patience`` epochs
        finished = stop or epoch == settings.epochs
        save_checkpoint(last, {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                               "epoch": epoch, "step": step, "history": history, "best": best, "bad": bad, "best_epoch": best_epoch,
                               "finished": finished,
                               "random": random_states(rng), "settings": resolved, "resumed_at": resumed_at,
                               "config": model.cfg.to_dict()})
        _write_log(run_dir / "train_log.csv", history)
        log(json.dumps(rec))
        if stop:
            log(f"early stop at epoch {epoch}: best date epoch {best_epoch['date']}, best dose epoch {best_epoch['dose']}")
        if stop_after_epoch is not None and epoch >= stop_after_epoch and not finished:
            log(f"stopped after epoch {epoch} as asked; run again with resume to continue")
            break
    if history:
        _write_log(run_dir / "train_log.csv", history)
    (run_dir / "settings.json").write_text(json.dumps({**resolved, "resumed_after_epochs": resumed_at, "best_date_epoch": best_epoch["date"],
                                                       "best_dose_epoch": best_epoch["dose"]}, indent=1))
    return history


@torch.no_grad()
def predict_rows(model: sf.SurvFormer, arrays: dict, rows: np.ndarray, device, batch_size: int = 1024,
                 dose_model: sf.SurvFormer | None = None):
    """Hazards [n, 731] (float32, last bin 1) and dose probabilities [n, K] of rows, with the median day of each row.

    The hazards (and so the median day) come from ``model`` (the date checkpoint); the dose probabilities come from ``dose_model``
    (the dose checkpoint) at that day. Without ``dose_model`` both come from ``model`` (runs that have one best.pt).

    Test rows use days_waited_at_origin so that the dose queries are conditioned on the median conditional day (clause 5.5).
    """
    haz, pr, days = [], [], []
    for lo in range(0, len(rows), batch_size):
        batch = to_tensors(gather_rows(arrays, rows[lo:lo + batch_size]), device)
        h, p, d = sf.predict_arrays(model, batch)
        if dose_model is not None:
            _, p, _ = sf.predict_arrays(dose_model, batch, d)
        haz.append(h.cpu().numpy().astype(np.float32))
        pr.append(p.cpu().numpy().astype(np.float32))
        days.append(d.cpu().numpy())
    k = arrays["candidate_is_real_slot"].shape[1]
    return (np.concatenate(haz) if haz else np.zeros((0, sf.N_DAYS), np.float32),
            np.concatenate(pr) if pr else np.zeros((0, k), np.float32),
            np.concatenate(days) if days else np.zeros(0, np.int64))


def calibration_by_regimen(arrays: dict, probs: np.ndarray, rows: np.ndarray, regimens: list | None = None) -> dict:
    """Mean predicted probability against the observed rate of each regimen of the reference dose, on rows that ended with a visit.

    Input: arrays, the dose probabilities of the rows [n, K] and the row positions (validation rows); regimens, the list
    of regimen_ids of the vocabulary (token t is regimens[t - 2]; without it the token itself is the key).
    Output: {regimen: {"n": candidates, "mean_predicted": ..., "observed_rate": ...}}. Calibration is measured and reported; this
    function does not correct it.
    Example: 4 candidates of regimen 7 with probabilities 0.5 and labels 1, 0, 0, 0 -> mean 0.5, observed 0.25.
    """
    ev = arrays["has_visit_event"][rows] == 1
    reg, lab, mask = (arrays["candidate_regimen_token"][rows][ev], arrays["candidate_is_given"][rows][ev],
                      arrays["candidate_is_real_slot"][rows][ev])
    pr = probs[ev]
    out = {}
    for token in np.unique(reg[mask]):
        sel = mask & (reg == token)
        key = int(regimens[token - 2]) if regimens is not None and token >= 2 else int(token)
        out[key] = {"n": int(sel.sum()), "mean_predicted": float(pr[sel].mean()), "observed_rate": float((lab[sel] == 1).mean())}
    return out


def load_model(path: Path, calendar: np.ndarray, device) -> sf.SurvFormer:
    """Rebuild the model from a checkpoint written by ``train`` (best.pt or last.pt)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = sf.SurvFormer(sf.SurvFormerConfig(**ck["config"]), calendar).to(device)
    model.load_state_dict(ck["model"])
    return model


def load_run_models(run_dir: Path, calendar: np.ndarray, device, checkpoint: str | None = None):
    """The models of a run folder: (date model, dose model). Output: two models when best_date.pt and best_dose.pt exist (the date
    model gives the hazards, the dose model the dose probabilities), else the same model twice from best.pt (runs made before the
    two checkpoints). ``checkpoint`` names one file (for example "last.pt") used for both. Example: load_run_models(run, calendar, "cpu")."""
    run_dir = Path(run_dir)
    if checkpoint is not None:
        m = load_model(run_dir / checkpoint, calendar, device)
        return m, m
    if (run_dir / "best_date.pt").exists() and (run_dir / "best_dose.pt").exists():
        return load_model(run_dir / "best_date.pt", calendar, device), load_model(run_dir / "best_dose.pt", calendar, device)
    m = load_model(run_dir / "best.pt", calendar, device)
    return m, m


def predict_next(model: sf.SurvFormer, states, vocab, seq_config=None, day=None, device="cpu", batch_size: int = 1024,
                 dose_model: sf.SurvFormer | None = None):
    """The interface of data contract clause 5.5: the next visit of each customer state.

    Input: the model; a list of due_dates.CustomerState; the Vocabulary and SequenceConfig of the run; optionally the day of the
    next visit (days since the last provider visit) on which the dose probabilities are conditioned: one number for every
    state or one number per state (an array in the order of the states); without it the median day of the distribution given
    the days already waited. Output: schedpred.evaluation.NextVisitPrediction with the hazards [n, 731] and one probability per
    candidate disease. Candidates beyond the query slots are scored in extra rows, none is dropped.
    Example: two states, one with 30 candidate diseases and one with 28 -> 58 rows in dose_probs.
    """
    import pandas as pd

    from schedpred.evaluation import NextVisitPrediction  # lazy: pandas and the evaluation code are not on the cluster
    from schedpred.survformer_sequence import encode_states

    enc = encode_states(states, vocab, seq_config)
    n_rows = len(enc["state_pos"])
    per_state = None if day is None else np.broadcast_to(np.asarray(day, dtype=np.int64), (len(states),))
    haz = np.zeros((len(states), sf.N_DAYS), dtype=np.float64)
    rec = []
    model.eval()
    for lo in range(0, n_rows, batch_size):
        sl = slice(lo, lo + batch_size)
        batch = to_tensors({k: v[sl] for k, v in enc.items() if isinstance(v, np.ndarray)}, device)
        d = None if per_state is None else torch.as_tensor(per_state[enc["state_pos"][sl]], dtype=torch.long, device=device)
        h, p, used = sf.predict_arrays(model, batch, d)
        if dose_model is not None:  # the dose probabilities of the dose checkpoint, at the day of the date checkpoint
            _, p, _ = sf.predict_arrays(dose_model, batch, used)
        h, p = h.cpu().numpy(), p.cpu().numpy()
        for j in range(h.shape[0]):
            r = lo + j
            if enc["candidate_chunk"][r] == 0:
                haz[enc["state_pos"][r]] = h[j]
            for slot, cid in enumerate(enc["slot_candidate_ids"][r]):
                if cid is not None:
                    rec.append((states[enc["state_pos"][r]].customer_id, cid, enc["slot_diseases"][r][slot], float(p[j, slot])))
    dose = pd.DataFrame(rec, columns=["customer_id", "candidate_id", "disease", "prob"])
    return NextVisitPrediction(customer_ids=np.array([s.customer_id for s in states]), hazards=np.clip(haz, 0.0, 1.0),
                               dose_probs=dose)


class SurvFormerPredictor:
    """A trained CQ-SurvFormer with everything predict_next needs, called like HazardModel.predict_next.

    Input of the constructor: the model, the Vocabulary and the SequenceConfig of the run, the device. ``from_run`` builds it
    from a run folder and its shard folder. Example: ``SurvFormerPredictor.from_run(run_dir, shards_dir).predict_next(states)``.
    """

    def __init__(self, model: sf.SurvFormer, vocab, seq_config=None, device="cpu", batch_size: int = 1024,
                 dose_model: sf.SurvFormer | None = None):
        """``model`` gives the hazards; ``dose_model`` (optional) gives the dose probabilities, else ``model`` gives both."""
        self.model, self.vocab, self.seq_config, self.device, self.batch_size = model, vocab, seq_config, device, batch_size
        self.dose_model = dose_model

    @classmethod
    def from_run(cls, run_dir: Path, shards_dir: Path, device="cpu", checkpoint: str | None = None) -> "SurvFormerPredictor":
        """Load best_date.pt (hazards) and best_dose.pt (dose probabilities) of ``run_dir``, or best.pt of an older run, with the vocabulary, the settings and the calendar of ``shards_dir`` (this computer only)."""
        from schedpred.survformer_data import load_manifest_vocab_calendar
        from schedpred.survformer_sequence import SequenceConfig, Vocabulary

        manifest, vocab, calendar = load_manifest_vocab_calendar(shards_dir)
        model, dose_model = load_run_models(run_dir, calendar, device, checkpoint)
        return cls(model, Vocabulary.from_dict(vocab), SequenceConfig(**manifest["config"]), device,
                   dose_model=None if dose_model is model else dose_model)

    def predict_with_days(self, states, days):
        """The call of the chaining driver: dose probabilities of every candidate at the given day of each state.

        Input: a list of states and ``days`` (days since the last provider visit, one per state, in the same order). Output:
        NextVisitPrediction in the order of the states whose dose_probs are the probabilities at that day, every candidate of every
        state present (the hazards are those of the history and do not depend on the day). It is predict_next(states, visit_days=days).
        Example: predict_with_days([state_a, state_b], [30, 120]).
        """
        states = list(states)
        days = np.asarray(days)
        if days.shape != (len(states),):
            raise ValueError(f"days must hold one number per state ({len(states)}), got shape {days.shape}")
        return self.predict_next(states, visit_days=days)

    def predict_next(self, states, visit_days: np.ndarray | None = None):
        """731 hazards and one probability per candidate disease for a state or a list of states.

        Input: a CustomerState or a list of them; visit_days (optional): the sampled day of the next visit for each state (days
        since the last provider visit), as the chaining driver passes it; without it the median day is used.
        Output: NextVisitPrediction for the customers in the order of the states.
        """
        states = [states] if not isinstance(states, (list, tuple)) else list(states)
        return predict_next(self.model, states, self.vocab, self.seq_config, day=visit_days, device=self.device,
                            batch_size=self.batch_size, dose_model=self.dose_model)
