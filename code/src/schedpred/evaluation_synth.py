"""Synthetic truth and synthetic prediction files for the evaluation (module: evaluation).

The evaluation must be ready before any model exists, so this file makes a small made-up world
whose answers are known: ``synthetic_truth`` draws customers with known next visits, and
``synthetic_prediction`` builds a ``NextVisitPrediction`` of a chosen quality:

- ``oracle``: the hazard is 1 on the true visit day, so AUC is 1 and the Brier score is 0;
- ``noise``: the true visit day is blurred with a random shift, so the quality is in between;
- ``random``: every customer gets the same hazard, so AUC is about 0.5.

The truth table has one row per customer, with the columns of ``evaluation_truth.TRUTH_COLUMNS``. Nothing here reads real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from schedpred import config
from schedpred.evaluation import HAZARD_DAYS, NextVisitPrediction
from schedpred.evaluation_truth import TRUTH_COLUMNS

QUALITIES = ("oracle", "noise", "random")
DISEASES = ("flu", "hepatitis_b", "measles", "hpv", "tetanus")
HORIZON_DAYS = 365  # follow-up from the origin: 2025-11-01 to 2026-10-31


def synthetic_truth(n_customers: int = 500, seed: int = config.SEED) -> pd.DataFrame:
    """Make the truth table of ``n_customers`` made-up customers.

    Each customer has a visit rate per day; the next three visits follow exponential waiting times,
    and visits after day 365 are not seen (censored at the end of the follow-up).
    Input: number of customers, seed. Output: DataFrame with the columns of ``TRUTH_COLUMNS``.
    Example: ``synthetic_truth(100, 1).visit_day_1.notna().mean()`` is about 0.6 to 0.7.
    """
    rng = np.random.default_rng(seed)
    rate = rng.gamma(shape=2.0, scale=1 / 400, size=n_customers)  # visits per day, mean 1 / 200
    gaps = rng.exponential(1.0 / rate[:, None], size=(n_customers, 3))
    days = np.ceil(np.cumsum(gaps, axis=1))
    days[days > HORIZON_DAYS] = np.nan
    waited = rng.integers(0, 300, size=n_customers)
    rows = {
        "customer_id": [f"c{i:05d}" for i in range(n_customers)],
        "sample_weight": rng.choice([14.38, 30.0, 6.0], size=n_customers, p=[0.7, 0.15, 0.15]),
        "days_waited_at_origin": waited,
        "age_bin": rng.choice(config.AGE_BIN_LABELS[:9] + ("18-35y",), size=n_customers),
        "customer_type": rng.choice(["package", "single", "hybrid"], size=n_customers),
        "history_group": rng.choice(["1 visit", "2-4 visits", "5+ visits"], size=n_customers),
    }
    for k in range(3):
        rows[f"visit_day_{k + 1}"] = days[:, k]
    for k in range(3):
        rows[f"diseases_{k + 1}"] = [
            tuple(sorted(rng.choice(DISEASES, size=rng.integers(1, 3), replace=False))) for _ in range(n_customers)
        ]
    rows["overdue_at_origin"] = (rng.random(n_customers) < 0.3).astype(int)
    truth = pd.DataFrame(rows)
    truth["strata_id"] = truth.age_bin + "|" + truth.customer_type
    truth["event"] = truth.visit_day_1.notna().astype(int)
    truth["time_day"] = truth.visit_day_1.fillna(HORIZON_DAYS)
    truth["is_visit_beyond_730_days"] = (truth.visit_day_1.notna() & ((truth.visit_day_1 + truth.days_waited_at_origin) > 730)).astype(int)
    for k in range(3):  # no visit means no disease set
        truth.loc[truth[f"visit_day_{k + 1}"].isna(), f"diseases_{k + 1}"] = None
    return truth[list(TRUTH_COLUMNS)]


def synthetic_prediction(truth: pd.DataFrame, quality: str = "oracle", seed: int = config.SEED) -> NextVisitPrediction:
    """Build the step 1 prediction of the given quality for every customer of ``truth``.

    Hazards are counted in days since the last visit, so the true visit day from the origin
    ``t`` is day ``days_waited_at_origin + t`` (capped at 730). Dose probabilities: one row per
    disease of the true first visit (prob 0.9 for oracle, 0.7 for noise, 0.5 for random) plus one
    wrong disease with prob 0.1.
    Input: truth table, quality in ``QUALITIES``, seed. Output: ``NextVisitPrediction``.
    Example: ``synthetic_prediction(truth, "oracle")`` gives hazard 1.0 on each true visit day.
    """
    if quality not in QUALITIES:
        raise ValueError(f"quality must be one of {QUALITIES}")
    rng = np.random.default_rng(seed + 1)
    n = len(truth)
    hazards = np.zeros((n, HAZARD_DAYS))
    waited = truth["days_waited_at_origin"].to_numpy()
    first = truth["visit_day_1"].to_numpy()
    for i in range(n):
        if quality == "random":
            hazards[i] = 0.003
        else:
            if np.isnan(first[i]):
                continue  # no visit in the follow-up: hazard 0 everywhere
            shift = 0 if quality == "oracle" else int(rng.integers(-40, 41))
            day = int(np.clip(waited[i] + first[i] + shift, waited[i] + 1, HAZARD_DAYS - 1))
            hazards[i, day - 1] = 1.0 if quality == "oracle" else 0.5
    prob_true = {"oracle": 0.9, "noise": 0.7, "random": 0.5}[quality]
    rows = []
    for cid, diseases in zip(truth["customer_id"], truth["diseases_1"]):
        wrong = DISEASES[int(rng.integers(len(DISEASES)))]
        for d in (diseases or ()):
            rows.append((cid, f"{cid}_{d}", d, prob_true))
        if wrong not in (diseases or ()):
            rows.append((cid, f"{cid}_{wrong}", wrong, 1 - prob_true))
    dose_probs = pd.DataFrame(rows, columns=["customer_id", "candidate_id", "disease", "prob"])
    return NextVisitPrediction(truth["customer_id"].to_numpy(), hazards, dose_probs)
