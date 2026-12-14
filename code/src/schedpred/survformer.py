"""CQ-SurvFormer: the candidate-query survival Transformer (report section "Deep Learning Model").

For one waiting spell the model reads the history of the customer (one token per past visit) and gives two things
for the next visit: 731 daily hazards (the chance of a visit on day j since the last provider visit, given no visit
before it) and, for every candidate dose, the chance that the dose is given at that visit.

* Visit token (the report's E_c): static embedding (age at the visit, sex, customer type at the visit) + disease
  embedding (multi-hot, summed) + product embedding + time-gap token embedding + source embedding + calendar
  (season) embedding of the date of the visit.
* Encoder: self-attention blocks with a causal mask (a visit sees only earlier visits). ``encoder="gru"`` replaces
  the self-attention by a GRU with the same inputs and outputs: it is the fallback encoder of the report and is
  off by default.
* Date head: the hidden state of the last visit -> 731 logits.
* Dose head: every candidate disease is a query (the disease, the reference dose, the candidate kind, the open planned dose, numbers
  about the history of the disease, and the due date relative to the day j of the visit); the queries attend to the
  visit history by cross-attention; one logit each.
* Loss: the plain sum of the discrete-time survival loss (with censoring and left truncation) and the plain binary
  cross-entropy of the dose head (no class weights).

This file imports only torch and numpy, so the cluster needs only the shard folder, this file,
survformer_data.py, survformer_training.py and scripts/survformer_train.py.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

N_DAYS = 731  # hazard_001 .. hazard_731; day 731 is the open-ended "later than two years" bin
MAX_DOSE_NUMBER = 32


@dataclass
class SurvFormerConfig:
    """Sizes of the model. Example: the main run uses d_model 128, 3 layers, 4 heads (about 1.0 million weights).

    vocab sizes and n_gap_tokens come from the manifest and vocab of the shard folder.
    """

    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    d_ff: int = 512
    dropout: float = 0.1
    encoder: str = "transformer"  # or "gru" (the fallback encoder, off by default)
    n_days: int = N_DAYS
    n_diseases: int = 2
    n_products: int = 2
    n_regimens: int = 2
    n_gap_tokens: int = 18
    n_calendar: int = 7

    def to_dict(self) -> dict:
        return asdict(self)


SIZES = {"small": dict(d_model=64, n_layers=2, n_heads=4, d_ff=256),
         "medium": dict(d_model=128, n_layers=3, n_heads=4, d_ff=512)}


def _scaled_age(age_days: torch.Tensor) -> torch.Tensor:
    """Age in days -> a number around 0..1 (log scale). Example: 365 days -> 0.60."""
    return torch.log1p(age_days.clamp(min=0).float()) / 10.0


def _signed_scale(x: torch.Tensor) -> torch.Tensor:
    """Signed log scale of a number of days. Example: -30 -> -0.49, 400 -> 0.86."""
    return torch.sign(x) * torch.log1p(x.abs()) / 7.0


class VisitEncoder(nn.Module):
    """Embeds the visits of the history and runs the encoder. Output: one hidden state per visit [B, L, d]."""

    def __init__(self, cfg: SurvFormerConfig, calendar: torch.Tensor):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.register_buffer("calendar", calendar.float(), persistent=False)  # [days, features], row 0 = 2020-01-01
        self.dis = nn.Embedding(cfg.n_diseases, d, padding_idx=0)
        self.prod = nn.Embedding(cfg.n_products, d, padding_idx=0)
        self.gap = nn.Embedding(cfg.n_gap_tokens, d, padding_idx=0)
        self.source = nn.Embedding(3, d, padding_idx=0)
        self.sex = nn.Embedding(3, d)
        self.ctype = nn.Embedding(4, d)
        self.age = nn.Linear(1, d)
        self.season = nn.Linear(cfg.n_calendar, d)
        self.dropped = nn.Linear(1, d)  # how many older visits did not fit in the history
        self.norm = nn.LayerNorm(d)
        if cfg.encoder == "gru":
            self.gru = nn.GRU(d, d, batch_first=True)
        else:
            layer = nn.TransformerEncoderLayer(d, cfg.n_heads, cfg.d_ff, cfg.dropout, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.blocks = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)

    def forward(self, batch: dict) -> torch.Tensor:
        mask = batch["history_is_real_visit"]  # [B, L] True for a real visit
        day = batch["history_visit_day_number"].long()
        season = self.calendar[day.clamp(0, self.calendar.shape[0] - 1)]
        dropped = (batch["visit_count"] - mask.sum(1)).clamp(min=0).float()
        age_at_visit = batch["age_days"].unsqueeze(1) - (batch["start_day_number"].unsqueeze(1) - day)
        x = (self.dis(batch["history_disease_tokens"].long()).sum(2) + self.prod(batch["history_product_tokens"].long()).sum(2)
             + self.gap(batch["history_gap_token"].long()) + self.source(batch["history_source_code"].long())
             + self.sex(batch["sex"].long()).unsqueeze(1) + self.ctype(batch["history_customer_type"].long())
             + self.age(_scaled_age(age_at_visit).unsqueeze(-1)) + self.season(season)
             + self.dropped(torch.log1p(dropped).unsqueeze(-1) / 4.0).unsqueeze(1))
        x = self.norm(x) * mask.unsqueeze(-1)
        if self.cfg.encoder == "gru":
            out, _ = self.gru(x)
            return out
        B, L = mask.shape
        eye = torch.eye(L, dtype=torch.bool, device=x.device)[None]
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=x.device))[None]
        # a visit sees earlier real visits and itself; a padded position sees only itself (so the softmax is defined)
        allowed = causal & (mask[:, None, :] | eye)
        bias = torch.zeros(B, L, L, device=x.device).masked_fill(~allowed, float("-inf"))
        bias = bias.repeat_interleave(self.cfg.n_heads, dim=0)
        return self.blocks(x, mask=bias)


class HazardHead(nn.Module):
    """The hidden state of the last visit -> 731 logits of the daily hazards."""

    def __init__(self, d: int, n_days: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_days))
        nn.init.constant_(self.net[2].bias, -5.0)  # start from a small daily hazard (about 0.7%), not 0.5

    def forward(self, last_state: torch.Tensor) -> torch.Tensor:
        return self.net(last_state)


N_CANDIDATE_NUMBERS = 13  # width of the numeric part of a candidate query, see DoseHead._numbers


class DoseHead(nn.Module):
    """Diseases as queries that attend to the visit history; one logit per candidate disease.

    A query is built from the disease, the reference dose (regimen, dose number, product), the candidate kind
    (series in progress, new disease or no series open), whether an open planned dose exists (a reminder row the system creates for every remaining dose, not a customer appointment), and numbers about the history of the
    disease (days since the open planned dose was created, doses received, days since the last dose, the waiting time after the last
    dose, three flags about the age range and the completed series) and the due date relative to the day of the visit.
    """

    def __init__(self, cfg: SurvFormerConfig):
        super().__init__()
        d = cfg.d_model
        self.dis = nn.Embedding(cfg.n_diseases, d, padding_idx=0)
        self.reg = nn.Embedding(cfg.n_regimens, d, padding_idx=0)
        self.prod = nn.Embedding(cfg.n_products, d, padding_idx=0)
        self.dose = nn.Embedding(MAX_DOSE_NUMBER + 1, d)
        self.kind = nn.Embedding(4, d)  # 0 padding, 1 series in progress, 2 new disease, 3 no series open
        self.open_planned_dose = nn.Embedding(2, d)
        self.numbers = nn.Linear(N_CANDIDATE_NUMBERS, d)
        self.query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())
        self.attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    @staticmethod
    def _numbers(batch: dict, day: torch.Tensor) -> torch.Tensor:
        """The numeric part of the queries, [B, K, 13]. The due date and the end of the waiting time enter as days minus
        ``day`` (the day of the visit), so the same due date reads differently for a visit on day 30 and on day 300.
        The age of the open planned dose enters as log(1 + days) / 8 (2,799 days -> 0.99; no such dose -> 0 with its flag 0).
        Example: a due date 40 days after the spell start and a visit on day 55 give -15 (the dose is 15 days overdue)."""
        f = lambda name: batch[name].float()
        d = day.float().unsqueeze(1)
        no_due = f("candidate_has_no_due_date")
        due = _signed_scale((f("candidate_days_until_due_date") - d) * (1 - no_due))
        has_wait = f("candidate_has_waiting_end_date")
        wait = _signed_scale((f("candidate_days_until_waiting_end") - d) * has_wait)
        sched, last = f("candidate_open_planned_dose_age_days"), f("candidate_days_since_last_dose")
        has_sched, has_last = (sched >= 0).float(), (last >= 0).float()
        cols = [due, no_due, wait, has_wait, torch.log1p(sched.clamp(min=0)) / 8.0, has_sched,
                torch.log1p(last.clamp(min=0)) / 6.0, has_last, torch.log1p(f("candidate_n_doses_received").clamp(min=0)) / 4.0,
                f("candidate_is_completed_regimen"), f("candidate_is_within_launched_age_range"),
                f("candidate_is_older_than_every_max_age"), f("candidate_has_waiting_time_regimen")]
        return torch.stack(cols, dim=-1)

    def forward(self, batch: dict, history: torch.Tensor, day: torch.Tensor) -> torch.Tensor:
        """Input: the batch, the hidden states of the visits [B, L, d] and the day of the visit [B] (days since
        the last provider visit). Output: logits [B, K]."""
        q = (self.dis(batch["candidate_disease_token"].long()) + self.reg(batch["candidate_regimen_token"].long())
             + self.prod(batch["candidate_product_token"].long())
             + self.dose(batch["candidate_dose_number"].long().clamp(0, MAX_DOSE_NUMBER))
             + self.kind(batch["candidate_kind_code"].long()) + self.open_planned_dose(batch["candidate_has_open_planned_dose"].long())
             + self.numbers(self._numbers(batch, day)))
        q = self.query(q)
        keys_pad = ~batch["history_is_real_visit"]
        a, _ = self.attn(q, history, history, key_padding_mask=keys_pad, need_weights=False)
        h = self.norm(q + a)
        return self.out(h).squeeze(-1)


class SurvFormer(nn.Module):
    """The whole model. forward(batch, day) -> (hazard logits [B, 731], dose logits [B, K])."""

    def __init__(self, cfg: SurvFormerConfig, calendar: np.ndarray | torch.Tensor):
        super().__init__()
        self.cfg = cfg
        self.encoder = VisitEncoder(cfg, torch.as_tensor(calendar))
        self.hazard = HazardHead(cfg.d_model, cfg.n_days)
        self.dose = DoseHead(cfg)

    def forward(self, batch: dict, day: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(batch)
        hazard_logits = self.hazard(h[:, -1])  # the last position is the last visit (left padding)
        if day is None:
            day = batch["duration_days"]
        return hazard_logits, self.dose(batch, h, day)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable weights. Example: the medium model has about one million."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def discrete_survival_loss(hazard_logits: torch.Tensor, duration: torch.Tensor, event: torch.Tensor,
                           entry_day: torch.Tensor | None = None) -> torch.Tensor:
    """Discrete-time survival loss with censoring and left truncation (Gensheimer and Narasimhan, 2019).

    Input: logits [B, 731]; duration [B] (1 to 731); event [B] (1 = a visit on day ``duration``, 0 = censored);
    entry_day [B] (days of the spell that were over before observation started; only days after it count).
    Output: the mean over the batch of -[event * log h_y + sum over the days j in (entry, y - event] of log(1 - h_j)],
    for a censored spell the sum runs up to y (up to 730 when y = 731, the open-ended bin).
    Example: duration 4, event 1 -> -[log h4 + log(1-h1) + log(1-h2) + log(1-h3)]; duration 3, event 0 ->
    -[log(1-h1) + log(1-h2) + log(1-h3)].
    """
    B, D = hazard_logits.shape
    j = torch.arange(1, D + 1, device=hazard_logits.device)[None, :]
    y = duration.long()[:, None]
    ev = event.long()[:, None]
    last_survived = torch.where(ev == 1, y - 1, torch.minimum(y, torch.full_like(y, D - 1)))
    entry = torch.zeros_like(y) if entry_day is None else entry_day.long()[:, None]
    survive = (j > entry) & (j <= last_survived)
    log_not = F.logsigmoid(-hazard_logits)
    log_h = F.logsigmoid(hazard_logits)
    event_term = (log_h * (j == y) * (ev == 1)).sum(1)
    return -(event_term + (log_not * survive).sum(1)).mean()


def dose_loss(dose_logits: torch.Tensor, label: torch.Tensor, mask: torch.Tensor,
              row_weight: torch.Tensor | None = None) -> torch.Tensor:
    """Plain binary cross-entropy of the dose head, averaged over the real candidate slots (no class weights).

    Input: logits, label (0/1) and mask [B, K]; row_weight [B] (1 for rows that ended with a visit, else 0: a spell with
    no visit has no dose label). Example: two real slots with logits 0 and labels 1 and 0 give log(2) = 0.693.
    """
    m = mask.float() * (1.0 if row_weight is None else row_weight[:, None])
    loss = F.binary_cross_entropy_with_logits(dose_logits, label.float(), reduction="none")
    return (loss * m).sum() / m.sum().clamp(min=1.0)


def median_day(hazards: torch.Tensor, days_waited: torch.Tensor) -> torch.Tensor:
    """Day of the visit used when no day is given: the median of the distribution given no visit up to the day waited.

    Input: hazards [B, 731] (probabilities) and days_waited [B]. Output: day [B] in 1..730 (the first day j after
    ``days_waited`` where the conditional chance of a visit by day j reaches one half; 730 when it never does).
    Example: constant hazard 0.01 and no days waited -> 69.
    """
    h = hazards.clamp(0, 1 - 1e-7)
    log_s = torch.cumsum(torch.log1p(-h), dim=1)
    j = torch.arange(1, h.shape[1] + 1, device=h.device)[None, :]
    base = torch.gather(torch.cat([torch.zeros_like(log_s[:, :1]), log_s], 1), 1, days_waited.long().clamp(0, h.shape[1])[:, None])
    cond_cdf = 1 - torch.exp(log_s - base)
    ok = (j > days_waited[:, None]) & (cond_cdf >= 0.5) & (j <= h.shape[1] - 1)
    first = torch.where(ok, j, torch.full_like(j, h.shape[1] - 1)).min(1).values
    return first.clamp(1, h.shape[1] - 1)


@torch.no_grad()
def predict_arrays(model: SurvFormer, batch: dict, day: torch.Tensor | None = None):
    """The model's output for a batch, as probabilities.

    Input: the batch of tensors and, optionally, the day of the visit [B] (days since the last provider visit)
    to condition the dose probabilities on. Without it the day is the median day of the conditional distribution
    given the days already waited (``days_waited_at_origin``; 0 for training rows).
    Output: hazards [B, 731] with the last bin set to 1 (the mass left after day 730 is "later"), the dose
    probabilities [B, K] and the day used [B]. Example: a customer who last came 60 days ago, with the median day
    of the next visit 97: the dose queries use "due date minus 97".
    """
    model.eval()
    h = model.encoder(batch)
    hazards = torch.sigmoid(model.hazard(h[:, -1]))
    if day is None:
        waited = batch.get("days_waited_at_origin", torch.zeros_like(batch["duration_days"]))
        day = median_day(hazards, waited)
    probs = torch.sigmoid(model.dose(batch, h, day))
    hazards = hazards.clone()
    hazards[:, -1] = 1.0
    return hazards, probs, day


def warmup_scale(step: int, warmup: int) -> float:
    """Learning-rate multiplier: linear warm-up to 1 over ``warmup`` steps. Example: step 100 of 200 -> 0.5."""
    return min(1.0, (step + 1) / max(1, warmup))


def lr_scale(step: int, warmup: int, total_steps: int, schedule: str = "constant", final_share: float = 0.1) -> float:
    """Learning-rate multiplier of a step: linear warm-up, then constant or a cosine decay to ``final_share`` at the last step.

    Input: the step (from 0), the warm-up steps, the total steps of the run (steps per epoch x epochs), ``schedule`` ("constant" or
    "cosine"), and the share of the peak rate left at the last step. Output: the multiplier of the peak learning rate.
    Example: warmup 200, total 6,930, cosine: step 0 -> 0.005, step 200 -> 1.0, step 3,565 -> 0.55, step 6,930 -> 0.1.
    """
    w = warmup_scale(step, warmup)
    if schedule == "constant":
        return w
    if schedule != "cosine":
        raise ValueError(f"unknown learning-rate schedule {schedule!r}")
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
    return w * (final_share + (1.0 - final_share) * 0.5 * (1.0 + math.cos(math.pi * progress)))
