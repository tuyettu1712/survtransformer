"""Two-part discrete-time hazard model (statistical baseline of the report).

The model has two parts, both logistic regressions, fitted on the tables of ``hazard_inputs.py``:

* the date part gives, for each day j = 1..731 after the last provider visit, the probability of a visit on
  that day given no visit before it (the daily hazard). It uses a linear spline over the day and the
  calendar, history and due-date features. Day 731 means "later than two years" and is a separate term;
* the dose part gives, for each candidate dose, the probability that it is given at the visit. It is fitted
  without class weights and without dropping rows; the thresholds are chosen on held-out customers.

``predict_next`` is the model interface of the data contract (clause 5.5): it returns a
``NextVisitPrediction`` (evaluation.py) with 731 hazards and one probability per candidate dose and
disease. ``write_predictions`` writes the two prediction files of clauses 5.2 and 5.3.

Other files of the module: hazard_inputs.py (the model inputs; called preprocess_hazard.py until 2026-12-09). New files of the module are named hazard_<content>.py.
"""

from __future__ import annotations

import csv
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from schedpred import config
from schedpred import hazard_inputs as ph
from schedpred.evaluation import HAZARD_DAYS, NextVisitPrediction

MODEL_NAME = "hazard_glm"


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def peak_memory_bytes() -> int:
    """Peak memory of this process so far, in bytes.

    The operating system reports the peak resident memory in kilobytes on Linux (the cluster) and in bytes on macOS
    (the Mac), so the Linux value is multiplied by 1,024. The peak only grows during a process, so the increase of a
    stage is the peak after the stage minus the peak before it.
    Example: a Linux report of 2,097,152 (kilobytes) gives 2,147,483,648 bytes.
    """
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak * 1024) if sys.platform.startswith("linux") else int(peak)


def memory_limit_bytes() -> int | None:
    """Memory limit of the job in bytes (Slurm variable SLURM_MEM_PER_NODE in megabytes, or the control group file), or None."""
    import os
    from pathlib import Path as _Path
    value = os.environ.get("SLURM_MEM_PER_NODE")
    if value and value.isdigit():
        return int(value) * 1024 * 1024
    cgroup = _Path("/sys/fs/cgroup/memory.max")
    try:
        text = cgroup.read_text().strip()
        return int(text) if text.isdigit() else None
    except OSError:
        return None


class StageTimer:
    """Context manager that records one line per stage: seconds, rows, columns and the peak memory after the stage.

    Input: the list of lines to append to (``lines``), the machine name ("mac" or "cluster"), a stage name, and the numbers of
    rows and columns the stage works on (0 when not meaningful). ``write_stage_resources`` writes the lines to a csv.
    Example: ``with StageTimer(lines, "cluster", "fit date part", 1_790_000, 64): ...`` appends one dictionary.
    """

    def __init__(self, lines: list, machine: str, stage: str, rows: int = 0, columns: int = 0):
        self.lines, self.machine, self.stage, self.rows, self.columns = lines, machine, stage, int(rows), int(columns)

    def __enter__(self) -> "StageTimer":
        self.start = time.time()
        self.peak_before = peak_memory_bytes()
        return self

    def __exit__(self, *exc) -> None:
        self.lines.append({
            "machine": self.machine, "stage": self.stage, "seconds": round(time.time() - self.start, 2), "rows": self.rows,
            "columns": self.columns, "peak_memory_bytes_before": self.peak_before, "peak_memory_bytes_after": peak_memory_bytes(),
            "memory_limit_bytes": memory_limit_bytes() or ""})


def write_stage_resources(lines: list, path: Path) -> None:
    """Write the lines of ``StageTimer`` to a csv file (columns: machine, stage, seconds, rows, columns, peak memory before and after, limit)."""
    columns = ["machine", "stage", "seconds", "rows", "columns", "peak_memory_bytes_before", "peak_memory_bytes_after", "memory_limit_bytes"]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(lines)


@dataclass
class LogisticPart:
    """One logistic regression with its coefficients; used by both parts of the model.

    Fields: coefficients (one per matrix column), intercept. ``fit`` uses the lbfgs solver of
    scikit-learn with sample weights scaled to mean 1 (so the penalty C has the same meaning for any
    weight scale). Example: after fit, ``probabilities(X)`` gives one number in (0, 1) per row.
    """

    C: float = 1.0
    max_iter: int = 200
    class_weight: str | None = None
    coefficients: np.ndarray = field(default_factory=lambda: np.zeros(0))
    intercept: float = 0.0
    n_iter: int = 0

    def fit(self, matrix: np.ndarray, label: np.ndarray, weight: np.ndarray) -> "LogisticPart":
        """Fit on a float32 matrix, 0/1 labels and positive weights. Output: self."""
        w = np.asarray(weight, dtype=np.float64)
        w = w / w.mean()
        model = LogisticRegression(C=self.C, solver="lbfgs", max_iter=self.max_iter, class_weight=self.class_weight)
        model.fit(matrix, label, sample_weight=w)
        self.coefficients = model.coef_[0].astype(np.float64)
        self.intercept = float(model.intercept_[0])
        self.n_iter = int(model.n_iter_[0])
        return self

    def probabilities(self, matrix: np.ndarray) -> np.ndarray:
        """Probability of label 1 for each row. Input: float32 matrix. Output: float64 array."""
        return _sigmoid(matrix.astype(np.float64) @ self.coefficients + self.intercept)


class DatePartModel(LogisticPart):
    """The date part: daily hazard of a visit. Input rows are person-days; see LogisticPart."""


class DosePartModel(LogisticPart):
    """The dose part: probability that a candidate dose is given at the visit.

    Fitted without class weights: the probabilities stay readable
    as chances, and the thresholds are chosen on held-out customers.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 200):
        super().__init__(C=C, max_iter=max_iter, class_weight=None)


def dose_pr_auc(label: np.ndarray, prob: np.ndarray, weight: np.ndarray | None = None) -> float:
    """Area under the precision-recall curve of the dose part (average precision), weighted.

    Input: 0/1 labels, predicted chances, optional row weights. Output: a number in [0, 1], NaN when there is no given dose.
    Example: 3 given doses among 100 rows that all get the 3 highest chances give 1.0.
    """
    from sklearn.metrics import average_precision_score
    label = np.asarray(label).astype(int)
    if label.sum() == 0:
        return float("nan")
    return float(average_precision_score(label, prob, sample_weight=weight))


def held_out_frames(validation: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn the held-out dose rows into the inputs of the shared threshold rule (``evaluation.select_dose_thresholds``).

    Input: validation rows with spell_id, customer_id, candidate_id, diseases (tuple), is_given_at_next_visit, prob, age_group, weight (one
    row per candidate dose of a spell that ended with a visit, from the held-out customers only). One spell per customer is
    used: the earliest one (the evaluation also scores one first visit per customer). Output: (held, dose_probs) where held has
    customer_id, age_bin, diseases_1 (the diseases of the doses given at that visit) and weight, and dose_probs has customer_id,
    candidate_id, disease, prob (one row per disease of each candidate dose). Example: a customer who got a 6-in-1 dose has six
    diseases in diseases_1 and six rows per candidate in dose_probs.
    """
    v = validation.copy()
    first = v.groupby("customer_id")["spell_id"].transform("min")
    v = v[v["spell_id"] == first].copy()
    v["diseases"] = [tuple(x) for x in v["diseases"]]  # lists of any array type become tuples
    true_sets: dict = {c: set() for c in v["customer_id"].unique()}
    for customer_id, diseases, given in zip(v["customer_id"], v["diseases"], v["is_given_at_next_visit"].astype(int)):
        if given == 1:
            true_sets[customer_id].update(diseases)
    info = v.drop_duplicates("customer_id").set_index("customer_id")
    held = pd.DataFrame({"customer_id": list(true_sets), "diseases_1": list(true_sets.values())})
    held["age_bin"] = info["age_group"].astype(str).reindex(held["customer_id"]).to_numpy()
    held["sample_weight"] = info["sample_weight"].astype(float).reindex(held["customer_id"]).to_numpy()
    probs = v[["customer_id", "candidate_id", "diseases", "prob"]].explode("diseases").rename(columns={"diseases": "disease"}).reset_index(drop=True)
    return held, probs


def tune_thresholds(validation: pd.DataFrame) -> tuple[dict, pd.DataFrame, tuple[pd.DataFrame, pd.DataFrame]]:
    """Dose thresholds per age group: calls the one rule shared by every model, ``evaluation.select_dose_thresholds``.

    An age group has its own threshold only with at least 50 given doses (customer and disease pairs) from at least 20
    customers on the held-out customers; every other group uses the common threshold (F1-best over all groups pooled).
    Input: the held-out dose rows (see ``held_out_frames``). Output: (thresholds, table, (held, dose_probs)) where thresholds
    is a dict from age group to threshold with the key "all" for the common one (groups that use it have no entry), table is
    the table of ``select_dose_thresholds`` and the last item holds the frames, for the sensitivity check.
    Example: 0-1 month with 2 given doses has no entry; thresholds["all"] is its threshold.
    """
    from schedpred import evaluation
    held, probs = held_out_frames(validation)
    table, common = evaluation.select_dose_thresholds(held, probs)
    thresholds = {"all": float(common)}
    for row in table.itertuples(index=False):
        if not row.uses_common_threshold:
            thresholds[str(row.age_bin)] = float(row.threshold)
    return thresholds, table, (held, probs)


def threshold_sensitivity(held: pd.DataFrame, probs: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Micro precision, recall and F1 of the held-out disease sets with the group rule and with the common threshold for every group.

    Input: the frames of ``tune_thresholds`` and its thresholds. Output: two rows (rule, micro_precision, micro_recall, micro_f1).
    Example: if every group is on the common threshold the two rows are equal.
    """
    from schedpred import evaluation, evaluation_metrics as em
    ids = held["customer_id"].to_numpy()
    true_sets = [set(x) for x in held["diseases_1"]]
    w = held["sample_weight"].to_numpy(float)
    group_cut = np.array([thresholds.get(str(g), thresholds["all"]) for g in held["age_bin"]])
    rows = []
    for name, cut in (("group threshold when the group has at least 50 given doses from 20 customers, else common", group_cut),
                      ("common threshold for every group", thresholds["all"])):
        score = em.precision_recall_f1(evaluation.disease_sets(probs, ids, cut), true_sets, w)
        rows.append({"rule": name, "micro_precision": score["micro_precision"], "micro_recall": score["micro_recall"], "micro_f1": score["micro_f1"]})
    return pd.DataFrame(rows)


@dataclass
class HazardModel:
    """The fitted two-part model with its preprocessors and thresholds.

    Fields: date_pre and dose_pre (fitted HazardPreprocessor of each part), date_part and dose_part
    (LogisticPart), thresholds (dict from age group to threshold, see ``tune_thresholds``).
    """

    date_pre: ph.HazardPreprocessor
    date_part: LogisticPart
    dose_pre: ph.HazardPreprocessor
    dose_part: LogisticPart
    thresholds: dict = field(default_factory=dict)
    threshold_table: pd.DataFrame | None = None  # the table of the shared threshold rule (not saved with the model)

    # ---- daily hazards ---------------------------------------------------------------------
    def hazards_for(self, spell_feat: pd.DataFrame, candidates: pd.DataFrame, chunk_customers: int = 2000,
                    days_waited: np.ndarray | None = None, open_state: pd.DataFrame | None = None) -> np.ndarray:
        """The 731 daily hazards of each customer.

        Input: spell_feat (one row per customer: the columns of ``hazard_inputs.spell_features``, with
        spell_id = the key used in ``candidates``) and candidates (clause 3.4 columns, spell_id = that key,
        days_until_due_date counted from the last provider visit). Output: float array (n, 731), row i for the
        i-th row of spell_feat; column j-1 is the probability of a visit on day j given none before it.
        Example: one customer with a booked dose due on day 28 gets a hazard that peaks around day 28.
        """
        n = len(spell_feat)
        out = np.zeros((n, HAZARD_DAYS), dtype=np.float32)
        due_index = ph.DueIndex(pd.Index(spell_feat["spell_id"]), candidates, days_waited, open_state)  # the open planned-dose state is that of the origin: day days_waited
        days = np.arange(1, HAZARD_DAYS + 1)
        for first in range(0, n, chunk_customers):
            idx = np.arange(first, min(first + chunk_customers, n))
            pos = np.repeat(idx, HAZARD_DAYS)
            day = np.tile(days, len(idx))
            part = spell_feat.iloc[pos].reset_index(drop=True)
            start = pd.to_datetime(part["start_date"]).to_numpy()
            rows = pd.concat([
                pd.DataFrame({"day": day.astype(np.int32)}),
                ph.hazard_calendar_features_of_dates(start + np.minimum(day, ph.MAX_OBSERVED_DAY) * np.timedelta64(1, "D")),
                due_index.features(pos, day),
            ], axis=1)
            spell_part = part.drop(columns=["spell_id", "customer_id", "start_date"])
            rows = pd.concat([rows, spell_part], axis=1)
            rows["candidate_count"] = due_index.candidate_count[pos].astype(np.float32)
            rows["open_planned_dose_count"] = due_index.open_planned_dose_row_count[pos].astype(np.float32)
            rows["age_at_day_months"] = (rows["age_at_spell_start_months"] + rows["day"] / ph.DAYS_PER_MONTH).astype(np.float32)
            out[idx] = self.date_part.probabilities(self.date_pre.transform(rows)).reshape(len(idx), HAZARD_DAYS)
        if not ph.DAY_731_ROW:
            out[:, -1] = 1.0  # the last bin takes everything that has not happened by day 730
        return np.clip(out, 0.0, 1.0)

    @staticmethod
    def median_days(hazards: np.ndarray, days_waited: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Median day of the visit given no visit during the days already waited.

        Input: hazards (n, 731) and the days already waited (n). Output: (day, is_later) where day is the first
        day j after the days waited at which the survival has fallen to half of its value at the days waited,
        and is_later is True when that never happens up to day 731 (the median is then 731 by convention, and
        the flag says so). Example: constant hazard 0.01, waited 0: S(j) = 0.99^j, half at j = 69.
        """
        h = np.clip(np.asarray(hazards, dtype=np.float64)[:, : HAZARD_DAYS - 1], 0.0, 1.0 - 1e-12)  # days 1..730 only
        log_s = np.cumsum(np.log1p(-h), axis=1)  # log S(j) for j = 1..730
        waited = np.clip(np.asarray(days_waited, dtype=np.int64), 0, HAZARD_DAYS)
        n = len(h)
        base = np.where(waited > 0, log_s[np.arange(n), np.clip(waited - 1, 0, HAZARD_DAYS - 2)], 0.0)
        base = np.where(waited >= HAZARD_DAYS - 1, log_s[:, -1], base)
        days = np.arange(1, HAZARD_DAYS)[None, :]
        reached = (log_s - base[:, None] <= np.log(0.5)) & (days > waited[:, None])
        found = reached.any(axis=1)
        first = np.where(found, reached.argmax(axis=1) + 1, HAZARD_DAYS)
        return first.astype(np.int64), ~found

    # ---- dose probabilities ----------------------------------------------------------------
    def dose_probabilities(self, spell_feat: pd.DataFrame, candidates: pd.DataFrame, visit_days: np.ndarray) -> pd.DataFrame:
        """Probability that each candidate dose is given at the visit, one row per disease of the dose.

        Input: spell_feat (one row per customer, as in hazards_for), candidates (clause 3.4 columns), and the
        visit day of each customer (row i of spell_feat, days since the last provider visit). Output:
        DataFrame with customer_id, candidate_id, disease, prob. A customer without candidates has no rows.
        Example: a 6-in-1 dose with probability 0.8 gives six rows with prob 0.8.
        """
        cand = ph.candidate_level(candidates)
        if cand.empty:
            return pd.DataFrame(columns=["customer_id", "candidate_id", "disease", "prob"])
        key = pd.DataFrame({"spell_id": spell_feat["spell_id"].to_numpy(), "visit_day": np.asarray(visit_days, dtype=np.int64)})
        cand = cand.merge(key, on="spell_id", how="inner")
        spell = spell_feat.drop(columns=["customer_id"]).set_index("spell_id")
        base = spell.loc[cand["spell_id"]].reset_index(drop=True)
        start = pd.to_datetime(base["start_date"]).to_numpy()
        visit_date = start + np.minimum(cand["visit_day"].to_numpy(), ph.MAX_OBSERVED_DAY) * np.timedelta64(1, "D")
        feats = ph.candidate_features(cand, cand["visit_day"].to_numpy(), visit_date)
        rows = pd.concat([feats, base.drop(columns=["start_date"])], axis=1)
        rows["age_at_day_months"] = (rows["age_at_spell_start_months"] + cand["visit_day"].to_numpy() / ph.DAYS_PER_MONTH).astype(np.float32)
        rows["diseases"] = cand["diseases"].to_numpy()
        prob = self.dose_part.probabilities(self.dose_pre.transform(rows))
        customer = spell_feat.set_index("spell_id")["customer_id"].loc[cand["spell_id"]].to_numpy()
        table = pd.DataFrame({"customer_id": customer, "candidate_id": cand["candidate_id"].to_numpy(),
                              "diseases": cand["diseases"].to_numpy(), "prob": prob})
        table = table.explode("diseases").rename(columns={"diseases": "disease"})
        return table[["customer_id", "candidate_id", "disease", "prob"]].reset_index(drop=True)

    # ---- the interface of clause 5.5 -------------------------------------------------------
    def predict_frames(self, spell_feat: pd.DataFrame, candidates: pd.DataFrame, days_waited: np.ndarray,
                       visit_days: np.ndarray | None = None, open_state: pd.DataFrame | None = None) -> tuple[NextVisitPrediction, pd.DataFrame]:
        """Predict the next visit for the customers in spell_feat.

        Input: spell_feat and candidates as in hazards_for, days_waited (days since the last visit at the
        origin, one per customer), and optionally visit_days (the day chosen by the chaining driver; when absent,
        the median day given no visit while waiting is used). Output: (NextVisitPrediction, info) where info has
        customer_id, visit_day and median_is_later (True when the median day was 731, so the dose probabilities were
        computed on day 731). Example: a customer who has waited 40 days with a hazard that rises near day 60
        gets a median day near 60 and dose probabilities computed for that day.
        """
        hazards = self.hazards_for(spell_feat, candidates, days_waited=days_waited, open_state=open_state)
        median, is_later = self.median_days(hazards, days_waited)
        used = median if visit_days is None else np.asarray(visit_days, dtype=np.int64)
        doses = self.dose_probabilities(spell_feat, candidates, used)
        prediction = NextVisitPrediction(
            customer_ids=spell_feat["customer_id"].to_numpy(dtype=object).astype(str),
            hazards=hazards.astype(np.float64),
            dose_probs=doses,
        )
        info = pd.DataFrame({"customer_id": spell_feat["customer_id"].to_numpy(), "visit_day": used,
                             "median_is_later": is_later if visit_days is None else np.zeros(len(used), dtype=bool)})
        return prediction, info

    def predict_next(self, states, visit_days: np.ndarray | None = None) -> NextVisitPrediction:
        """predict_next of clause 5.5: 731 hazards and one probability per candidate dose.

        Input: a CustomerState (due_dates.py) or a list of them; optionally visit_days (the sampled day of the
        next visit for each state, given by the chaining driver). Output: NextVisitPrediction for the customers in
        the order of the states. The features of a state come from its visits up to the last provider
        visit, its static profile and its candidates, exactly as in training.
        Example: ``model.predict_next([state1, state2]).hazards.shape == (2, 731)``.
        """
        states = [states] if not isinstance(states, (list, tuple)) else list(states)
        spell_feat, candidates, waited = states_to_frames(states)
        prediction, _info = self.predict_frames(spell_feat, candidates, waited, visit_days)
        return prediction

    # ---- saving ----------------------------------------------------------------------------
    def save(self, folder: Path) -> None:
        """Write the model to a folder: two preprocessors (JSON), two coefficient files (npz), thresholds (JSON)."""
        import json
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.date_pre.save(folder / "date_preprocessor.json")
        self.dose_pre.save(folder / "dose_preprocessor.json")
        for name, part in (("date", self.date_part), ("dose", self.dose_part)):
            np.savez(folder / f"{name}_part.npz", coefficients=part.coefficients, intercept=part.intercept, C=part.C)
        (folder / "thresholds.json").write_text(json.dumps(self.thresholds, indent=1))

    @staticmethod
    def load(folder: Path) -> "HazardModel":
        """Read a model written by ``save``. Input: the folder. Output: a HazardModel ready to predict."""
        import json
        folder = Path(folder)
        parts = {}
        for name in ("date", "dose"):
            data = np.load(folder / f"{name}_part.npz")
            parts[name] = LogisticPart(C=float(data["C"]), coefficients=data["coefficients"], intercept=float(data["intercept"]))
        return HazardModel(
            date_pre=ph.HazardPreprocessor.load(folder / "date_preprocessor.json"), date_part=parts["date"],
            dose_pre=ph.HazardPreprocessor.load(folder / "dose_preprocessor.json"), dose_part=parts["dose"],
            thresholds=json.loads((folder / "thresholds.json").read_text()))


def states_to_frames(states: list) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Turn CustomerState objects into the three inputs of ``predict_frames``.

    Output: (spell_feat, candidates, days_waited). The spell key (spell_id) is the customer id. The history
    features are those of the customer's last provider visit (same function as in training), and the
    candidates come from the state with days_until_due_date counted from that visit.
    Example: two states give a spell_feat with two rows and a days_waited array of length 2.
    """
    spell_rows, cand_parts, waited = [], [], []
    for s in states:
        visits = s.visits.copy()
        visits["customer_id"] = s.customer_id
        last = pd.Timestamp(s.last_provider_visit)
        # the same function as in training (spell start = the last provider visit); uses entered_in_system_date when the visits have it
        h = ph.history_at_starts(visits, pd.DataFrame({"key": [s.customer_id], "customer_id": [s.customer_id], "start_date": [last]})).iloc[0]
        static = s.static
        birth = pd.Timestamp(s.birth_date)
        first_visit = pd.Timestamp(static.get("first_visit_date", last))
        entry = {
            "spell_id": s.customer_id, "customer_id": s.customer_id, "start_date": last, "sex": static.get("sex", "unknown") or "unknown",
            "age_at_spell_start_months": (last - birth).days / ph.DAYS_PER_MONTH,
            "age_at_first_visit_months": (first_visit - birth).days / ph.DAYS_PER_MONTH,
            "has_no_history": int(h["has_no_history"]),
        }
        for c in ph.HISTORY_COLUMNS:
            entry[c] = float(h[c])
        doses = getattr(s, "doses", None)
        if doses is not None and len(doses):
            d = doses.copy()
            d["customer_id"] = s.customer_id
            dh = ph.dose_history_features(d, last, all_keys=[s.customer_id]).iloc[0]  # cut at the spell start, as in training
            entry.update({c: float(dh[c]) for c in ph.DOSE_HISTORY_COLUMNS})
        else:
            entry.update({"past_switch_count": 0.0, "mean_past_delay_days": 0.0, "is_past_delay_missing": 1.0})
        spell_rows.append(entry)
        c = s.candidates.copy()
        for col, default in (("is_interval_missing", False), ("has_open_planned_dose", 0), ("open_planned_dose_age_days", np.nan), ("days_until_due_date", np.nan),
                             ("is_completed_regimen", False), ("n_doses_received", 0), ("days_since_last_dose", np.nan), ("is_within_launched_age_range", True),
                             ("is_older_than_every_max_age", False), ("has_waiting_time_regimen", False), ("waiting_time_end_date", pd.NaT)):
            if col not in c.columns:
                c[col] = default
        c["spell_id"] = s.customer_id
        cand_parts.append(c)
        waited.append(int(s.days_waited))
    spell_feat = pd.DataFrame(spell_rows)
    for col in ("age_at_spell_start_months", "age_at_first_visit_months"):
        spell_feat[col] = spell_feat[col].astype(np.float32)
    candidates = pd.concat(cand_parts, ignore_index=True) if cand_parts else pd.DataFrame()
    return spell_feat, candidates, np.array(waited, dtype=np.int64)


def write_predictions(prediction: NextVisitPrediction, folder: Path, origin: pd.Timestamp, chain_step: int,
                      days_waited: np.ndarray, thresholds: dict | None = None,
                      age_group: pd.Series | None = None, model_name: str = MODEL_NAME) -> tuple[Path, Path]:
    """Write next_visit.parquet and dose_probs.parquet (clauses 5.2 and 5.3) into folder/predictions/.

    Input: the prediction, the run folder, the forecast origin, the chain step (1, 2 or 3), days waited at the
    origin per customer (same order as prediction.customer_ids), the thresholds from ``tune_thresholds`` and
    an optional Series of age groups indexed by customer id (rows of a group use that group's threshold, any
    other row uses the "all" threshold). Output: the two file paths.
    Example: one customer with hazard 0.01 everywhere gives one row with hazard_001 .. hazard_731 = 0.01.
    """
    out = Path(folder) / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    visit, doses = prediction_frames(prediction, origin, chain_step, days_waited, thresholds, age_group, model_name)
    visit.to_parquet(out / "next_visit.parquet", index=False)
    doses.to_parquet(out / "dose_probs.parquet", index=False)
    return out / "next_visit.parquet", out / "dose_probs.parquet"


def prediction_frames(prediction: NextVisitPrediction, origin: pd.Timestamp, chain_step: int, days_waited: np.ndarray, thresholds: dict | None = None,
                      age_group: pd.Series | None = None, model_name: str = MODEL_NAME) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two tables of clauses 5.2 and 5.3 for a prediction: (next_visit, dose_probs). Same arguments as ``write_predictions``.

    Used by ``write_predictions`` and by the prediction stage on the Mac, which appends one block of customers at a time to the parquet files.
    Example: a block of 2,000 customers gives 2,000 next_visit rows and one dose_probs row per candidate and disease.
    """
    columns = {f"hazard_{j:03d}": prediction.hazards[:, j - 1] for j in range(1, HAZARD_DAYS + 1)}
    visit = pd.DataFrame({"model": model_name, "customer_id": prediction.customer_ids, "origin": pd.Timestamp(origin).date(),
                          "chain_step": int(chain_step), "days_waited_at_origin": np.asarray(days_waited, dtype=np.int64), **columns})
    doses = prediction.dose_probs.copy()
    thr = thresholds or {"all": 0.5}
    if age_group is not None:
        groups = doses["customer_id"].map(age_group).astype(str)
        cutoff = groups.map(lambda g: thr.get(g, thr.get("all", 0.5)))
    else:
        cutoff = pd.Series(thr.get("all", 0.5), index=doses.index)
    doses.insert(0, "model", model_name)
    doses.insert(2, "origin", pd.Timestamp(origin).date())
    doses.insert(3, "chain_step", int(chain_step))
    doses["predicted"] = (doses["prob"].to_numpy() >= cutoff.to_numpy()).astype(np.int8)
    return visit, doses


@dataclass
class FitReport:
    """What a training run did: row counts and the settings used (written to metrics_train.csv by the script)."""

    n_spells: int
    n_rows_full: int
    n_rows_kept: int
    n_label1: int
    n_columns: int
    customers_used_share: float
    date_iterations: int
    dose_iterations: int
    n_dose_rows: int
    n_dose_rows_full: int = 0
    no_visit_weekday_check: pd.DataFrame | None = None  # kept weights against true no-visit days per weekday (weekday_check.csv)


def _stage(lines: list | None, stage: str, rows: int = 0, columns: int = 0, machine: str = "mac"):
    """A StageTimer when a list of lines is given, else a context that does nothing."""
    import contextlib
    return StageTimer(lines, machine, stage, rows, columns) if lines is not None else contextlib.nullcontext()


def _out_of_memory(stage: str) -> MemoryError:
    return MemoryError(f"out of memory in the stage '{stage}': the run stops and does not drop customers or rows "
                       f"(training by chunks of customers would change the fit and is not done here)")


@dataclass
class DatePartInputs:
    """Everything the date part needs, built on the training customers (the held-out customers are left out).

    Fields: matrix (float32, one row per kept person-day), label, weight, date_pre (the fitted scaling and encoding), the counts
    of the full and the kept table, and the objects the dose part reuses (spells_used, feat, cand_used, holdout, train_spells, table).
    """

    matrix: np.ndarray
    label: np.ndarray
    training_weight: np.ndarray
    date_pre: "ph.HazardPreprocessor"
    n_rows_full: int
    n_label1: int
    table: pd.DataFrame
    spells_used: pd.DataFrame
    feat: pd.DataFrame
    cand_used: pd.DataFrame
    holdout: pd.Series
    train_spells: pd.DataFrame
    weekday_check: pd.DataFrame | None = None  # ph.no_visit_weight_check of the kept rows


def prepare_date_part(
    spells: pd.DataFrame, customer: pd.DataFrame, visits: pd.DataFrame, candidates: pd.DataFrame, cutoff: pd.Timestamp,
    no_visit_block_days: int = 7, seed: int = 0, dose_feat: pd.DataFrame | None = None,
    stage_lines: list | None = None, open_state: pd.DataFrame | None = None,
) -> DatePartInputs:
    """The date-part inputs: spell features, person-day rows (one no-visit day per calendar-week block), scaling, the matrix.

    Input: the part 3 tables, the cut-off (the forecast origin), the block length, the seed, optional dose features and
    an optional list for the stage lines. Every customer is used; 15% (seeded hash of the id, ``hazard_is_validation_customer``) are left
    out of the training rows. Output: a ``DatePartInputs``. A MemoryError names the stage; no customer or row is dropped.
    Example: 100 customers with 4 spells each give a matrix with one row per kept person-day and one column per scaled feature.
    """
    train = spells[spells["split"] == "train"]
    ids = pd.Index(train["customer_id"].unique())
    spells_used = spells[spells["customer_id"].isin(ids)]
    holdout = pd.Series(ph.hazard_is_validation_customer(ids.to_numpy(), seed=ph.HAZARD_VALIDATION_CUSTOMER_SEED), index=ids)  # same split as the other models
    stage = "spell features"
    try:
        with _stage(stage_lines, stage, len(train)):
            feat = ph.spell_features(spells_used[spells_used["split"] == "train"], visits, customer, dose_feat)
            cand_used = candidates[candidates["spell_id"].isin(feat["spell_id"])]
        train_spells = spells_used[spells_used["customer_id"].map(~holdout)]
        stage = "person-day rows"
        with _stage(stage_lines, stage, len(train_spells)):
            pdays = ph.build_person_days(train_spells, feat, cand_used, cutoff=cutoff, no_visit_block_days=no_visit_block_days,
                                         seed=seed, open_state=open_state)
        table = pdays.table
        stage = "date part: scaling and matrix"
        with _stage(stage_lines, stage, len(table)):
            date_pre = ph.date_preprocessor().fit(table, table["training_weight"].to_numpy())
            matrix = date_pre.transform(table)
    except MemoryError as error:
        raise _out_of_memory(stage) from error
    return DatePartInputs(matrix=matrix, label=table["label"].to_numpy(), training_weight=table["training_weight"].to_numpy(), date_pre=date_pre,
                          n_rows_full=pdays.n_full_rows, n_label1=pdays.n_label1, table=table, spells_used=spells_used, feat=feat,
                          cand_used=cand_used, holdout=holdout, train_spells=train_spells,
                          weekday_check=ph.no_visit_weight_check(table, pdays.true_no_visit_days))


@dataclass
class GroupedDateInputs:
    """The date-part inputs built group by group of customers.

    Fields: date_pre (the fitted scaling), n_rows, n_columns, n_rows_full, n_label1, n_groups, weekday_check (``ph.combine_weekday_checks``), and,
    when no folder was given, matrix, label and training_weight in the order of the groups; ``table`` holds the person-day tables of all groups
    only when ``keep_tables`` was set (tests). With a folder the arrays are written there, shuffled, and these three stay None.
    """

    date_pre: "ph.HazardPreprocessor"
    n_rows: int
    n_columns: int
    n_rows_full: int
    n_label1: int
    n_groups: int
    weekday_check: pd.DataFrame
    matrix: np.ndarray | None = None
    label: np.ndarray | None = None
    training_weight: np.ndarray | None = None
    table: pd.DataFrame | None = None
    manifest: dict | None = None


def prepare_date_part_in_groups(
    spells: pd.DataFrame, customer: pd.DataFrame, cutoff: pd.Timestamp, load_group, no_visit_block_days: int = 7, seed: int = 0,
    customers_per_group: int = 100_000, stage_lines: list | None = None, folder: Path | None = None, settings: dict | None = None,
    shuffle_seed: int = 0, keep_tables: bool = False,
) -> GroupedDateInputs:
    """The date-part inputs, built by groups of customers so that memory does not grow with the number of customers.

    Same rows as ``prepare_date_part``: the training customers (15% held out by the same seeded hash), the same person-day rows, the same
    scaling. The customers are cut into groups of ``customers_per_group`` in the order of their first training spell. For each group
    ``load_group(customer_ids, group_spells)`` returns a dictionary with visits, candidates, dose_feat and open_state of that group only (the
    script reads just the needed columns of the parquet files, filtered on the group, so the other customers never enter memory).
    Pass 1 builds each group and adds up the weighted means and variances, the categories and the weekday counts. The scaling is fitted from
    those sums. Pass 2 builds each group again (the draw of the no-visit days depends on the spell only, so the rows are the same), scales it
    and writes it into the matrix. With a folder the matrix, label and weight are written shuffled with ``shuffle_seed`` in chunks, with
    manifest.json and date_preprocessor.json, and nothing but the final files stays; without a folder they are returned in memory.
    The scaled numbers agree with the one-pass build to about 1e-6 (the sums are added in another order); counts, labels, weights and the
    rows themselves are equal. Example: 250,000 customers with ``customers_per_group`` 100,000 give three groups.
    """
    train = spells[spells["split"] == "train"]
    ids = pd.Index(train["customer_id"].unique())
    holdout = pd.Series(ph.hazard_is_validation_customer(ids.to_numpy(), seed=ph.HAZARD_VALIDATION_CUSTOMER_SEED), index=ids)
    kept_ids = ids[~holdout.to_numpy()]
    groups = [kept_ids[i:i + customers_per_group] for i in range(0, len(kept_ids), customers_per_group)]

    def group_table(group_ids: pd.Index) -> "ph.PersonDays":
        group_spells = train[train["customer_id"].isin(group_ids)]
        data = load_group(group_ids, group_spells)
        feat = ph.spell_features(group_spells, data["visits"], customer, data.get("dose_feat"))
        candidates = data["candidates"]
        candidates = candidates[candidates["spell_id"].isin(feat["spell_id"])]
        return ph.build_person_days(group_spells, feat, candidates, cutoff=cutoff, no_visit_block_days=no_visit_block_days, seed=seed,
                                    open_state=data.get("open_state"))

    date_pre = ph.date_preprocessor()
    moments = ph.WeightedMoments(len(date_pre.numeric))
    categories = {name: set() for name in date_pre.categorical}
    checks, counts = [], []
    n_full = n_label1 = 0
    stage = "person-day rows, pass 1 (sums)"
    try:
        with _stage(stage_lines, stage, len(kept_ids)):
            for group_ids in groups:
                pdays = group_table(group_ids)
                table = pdays.table
                moments.add(table[date_pre.numeric].to_numpy(dtype=np.float64), table["training_weight"].to_numpy())
                for name in date_pre.categorical:
                    categories[name].update(pd.Series(table[name]).astype(str).unique().tolist())
                checks.append(ph.no_visit_weight_check(table, pdays.true_no_visit_days))
                counts.append(len(table))
                n_full += pdays.n_full_rows
                n_label1 += pdays.n_label1
                del pdays, table
        date_pre.fit_from_sums(moments, categories)
        n_rows, n_columns = int(sum(counts)), len(date_pre.column_names)
        stage = "date part: matrix by groups (pass 2)"
        with _stage(stage_lines, stage, n_rows, n_columns):
            folder = Path(folder) if folder is not None else None
            if folder is not None:
                folder.mkdir(parents=True, exist_ok=True)
                matrix = np.lib.format.open_memmap(folder / "_date_matrix_by_groups.npy", mode="w+", dtype=np.float32, shape=(n_rows, n_columns))
            else:
                matrix = np.empty((n_rows, n_columns), dtype=np.float32)
            label = np.empty(n_rows, dtype=np.int8)
            weight = np.empty(n_rows, dtype=np.float32)
            tables, first = [], 0
            for group_ids, n_group in zip(groups, counts):
                table = group_table(group_ids).table
                if len(table) != n_group:
                    raise RuntimeError("a group gave another number of rows in pass 2 than in pass 1")
                matrix[first:first + n_group] = date_pre.transform(table)
                label[first:first + n_group] = table["label"].to_numpy()
                weight[first:first + n_group] = table["training_weight"].to_numpy()
                if keep_tables:
                    tables.append(table)
                first += n_group
                del table
    except MemoryError as error:
        raise _out_of_memory(stage) from error
    result = GroupedDateInputs(date_pre=date_pre, n_rows=n_rows, n_columns=n_columns, n_rows_full=n_full, n_label1=n_label1, n_groups=len(groups),
                               weekday_check=ph.combine_weekday_checks(checks), table=pd.concat(tables, ignore_index=True) if keep_tables else None)
    if folder is None:
        result.matrix, result.label, result.training_weight = matrix, label, weight
        return result
    with _stage(stage_lines, "write anonymous inputs (shuffled, in chunks)", n_rows, n_columns):
        order = np.random.default_rng(shuffle_seed).permutation(n_rows)
        shuffled = np.lib.format.open_memmap(folder / "date_matrix.npy", mode="w+", dtype=np.float32, shape=(n_rows, n_columns))
        chunk = 500_000
        for start in range(0, n_rows, chunk):
            shuffled[start:start + chunk] = matrix[order[start:start + chunk]]
        shuffled.flush()
        del shuffled, matrix
        (folder / "_date_matrix_by_groups.npy").unlink()
        np.save(folder / "date_label.npy", label[order])
        np.save(folder / "date_training_weight.npy", weight[order])
        result.manifest = ph.write_anonymous_date_metadata(folder, date_pre, {**(settings or {}), "customers_per_group": int(customers_per_group),
                                                           "n_groups": len(groups)}, n_rows, n_columns, shuffle_seed)
    return result


def save_dose_part(folder: Path, dose_pre: "ph.HazardPreprocessor", dose_part: "LogisticPart") -> None:
    """Write the fitted dose part (scaling JSON and coefficients) to a folder, next to the date part. Input: folder, preprocessor, fitted part."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    dose_pre.save(folder / "dose_preprocessor.json")
    np.savez(folder / "dose_part.npz", coefficients=dose_part.coefficients, intercept=dose_part.intercept, C=dose_part.C)


def prepare_dose_part_in_groups(
    spells: pd.DataFrame, customer: pd.DataFrame, load_group, customers_per_group: int = 100_000, stage_lines: list | None = None,
    folder: Path | None = None, shuffle_seed: int = 0, keep_rows: bool = False,
) -> GroupedDateInputs:
    """The dose-part inputs (one row per candidate dose of a training spell that ends with a visit), built by groups of customers like the date part.

    Only the training customers (the 15% held out by the same seeded hash are left out: their rows are built on the Mac when the thresholds are tuned).
    ``load_group(customer_ids, group_spells)`` returns visits, candidates (the final candidate columns) and dose_feat of the group. Pass 1 adds up
    the weighted means and variances (weight sample_weight), the categories and the diseases; pass 2 scales each group and writes dose_matrix.npy,
    dose_label.npy, dose_weight.npy, dose_preprocessor.json (shuffled with ``shuffle_seed``) into ``folder``, or returns them in memory.
    Example: 3 groups of customers give the same rows as one pass over all of them, scaled the same way up to rounding.
    """
    train = spells[spells["split"] == "train"]
    ids = pd.Index(train["customer_id"].unique())
    holdout = pd.Series(ph.hazard_is_validation_customer(ids.to_numpy(), seed=ph.HAZARD_VALIDATION_CUSTOMER_SEED), index=ids)
    kept_ids = ids[~holdout.to_numpy()]
    groups = [kept_ids[i:i + customers_per_group] for i in range(0, len(kept_ids), customers_per_group)]

    def group_rows(group_ids: pd.Index) -> pd.DataFrame:
        group_spells = train[train["customer_id"].isin(group_ids)]
        data = load_group(group_ids, group_spells)
        feat = ph.spell_features(group_spells, data["visits"], customer, data.get("dose_feat"))
        candidates = data["candidates"]
        return ph.build_candidate_rows(group_spells, feat, candidates[candidates["spell_id"].isin(feat["spell_id"])])

    pre = ph.dose_preprocessor()
    moments = ph.WeightedMoments(len(pre.numeric))
    categories = {name: set() for name in pre.categorical}
    diseases, counts = set(), []
    stage = "dose rows, pass 1 (sums)"
    try:
        with _stage(stage_lines, stage, len(kept_ids)):
            for group_ids in groups:
                rows = group_rows(group_ids)
                moments.add(rows[pre.numeric].to_numpy(dtype=np.float64), rows["sample_weight"].to_numpy())
                for name in pre.categorical:
                    categories[name].update(pd.Series(rows[name]).astype(str).unique().tolist())
                diseases.update(d for tup in rows["diseases"] for d in tup)
                counts.append(len(rows))
                del rows
        pre.fit_from_sums(moments, categories, diseases)
        n_rows, n_columns = int(sum(counts)), len(pre.column_names)
        stage = "dose part: matrix by groups (pass 2)"
        with _stage(stage_lines, stage, n_rows, n_columns):
            folder = Path(folder) if folder is not None else None
            if folder is not None:
                folder.mkdir(parents=True, exist_ok=True)
                matrix = np.lib.format.open_memmap(folder / "_dose_matrix_by_groups.npy", mode="w+", dtype=np.float32, shape=(n_rows, n_columns))
            else:
                matrix = np.empty((n_rows, n_columns), dtype=np.float32)
            label = np.empty(n_rows, dtype=np.int8)
            weight = np.empty(n_rows, dtype=np.float32)
            kept, first = [], 0
            for group_ids, n_group in zip(groups, counts):
                rows = group_rows(group_ids)
                if len(rows) != n_group:
                    raise RuntimeError("a group gave another number of dose rows in pass 2 than in pass 1")
                matrix[first:first + n_group] = pre.transform(rows)
                label[first:first + n_group] = rows["is_given_at_next_visit"].to_numpy().astype(np.int8)
                weight[first:first + n_group] = rows["sample_weight"].to_numpy()
                if keep_rows:
                    kept.append(rows)
                first += n_group
                del rows
    except MemoryError as error:
        raise _out_of_memory(stage) from error
    result = GroupedDateInputs(date_pre=pre, n_rows=n_rows, n_columns=n_columns, n_rows_full=n_rows, n_label1=int(label.sum()), n_groups=len(groups),
                               weekday_check=pd.DataFrame(), table=pd.concat(kept, ignore_index=True) if keep_rows else None)
    if folder is None:
        result.matrix, result.label, result.training_weight = matrix, label, weight
        return result
    with _stage(stage_lines, "write dose inputs (shuffled, in chunks)", n_rows, n_columns):
        order = np.random.default_rng(shuffle_seed).permutation(n_rows)
        shuffled = np.lib.format.open_memmap(folder / "dose_matrix.npy", mode="w+", dtype=np.float32, shape=(n_rows, n_columns))
        for start in range(0, n_rows, 500_000):
            shuffled[start:start + 500_000] = matrix[order[start:start + 500_000]]
        shuffled.flush()
        del shuffled, matrix
        (folder / "_dose_matrix_by_groups.npy").unlink()
        np.save(folder / "dose_label.npy", label[order])
        np.save(folder / "dose_weight.npy", weight[order])
        pre.save(folder / "dose_preprocessor.json")
        result.manifest = {"dose_rows": n_rows, "dose_columns": n_columns, "dose_column_names": list(pre.column_names), "dose_groups": len(groups)}
    return result


def fit_date_part(matrix: np.ndarray, label: np.ndarray, weight: np.ndarray, C: float = 1.0, max_iter: int = 200,
                  stage_lines: list | None = None, machine: str = "mac") -> "DatePartModel":
    """Fit the date part on a matrix. It needs no customer id: this is the step that runs on the cluster.

    Input: the float32 matrix, 0/1 labels, positive weights, the penalty C, the iteration limit, optional stage lines and the machine name.
    Output: the fitted DatePartModel. A MemoryError names the stage and the sizes. Example: a (1,790,000 x 64) matrix gives 64 coefficients.
    """
    try:
        with _stage(stage_lines, "date part: fit", len(matrix), matrix.shape[1], machine):
            return DatePartModel(C=C, max_iter=max_iter).fit(matrix, label, weight)
    except MemoryError as error:
        raise _out_of_memory(f"date part: fit ({len(matrix)} rows x {matrix.shape[1]} columns)") from error


def save_date_part(folder: Path, date_pre: "ph.HazardPreprocessor", date_part: "LogisticPart") -> None:
    """Write the fitted date part (scaling JSON and coefficients) to a folder. Input: folder, preprocessor, fitted part."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    date_pre.save(folder / "date_preprocessor.json")
    np.savez(folder / "date_part.npz", coefficients=date_part.coefficients, intercept=date_part.intercept, C=date_part.C)


def validation_with_probabilities(dose_val: pd.DataFrame, spells_used: pd.DataFrame, customer: pd.DataFrame,
                                  dose_pre: "ph.HazardPreprocessor", dose_part: "LogisticPart") -> pd.DataFrame:
    """The held-out dose rows with the probability of the fitted dose part and the age group of each customer at the visit.

    Input: the dose rows of the held-out customers (``hazard_inputs.build_candidate_rows``), the spells (end_date), the customer table (birth_date),
    the dose preprocessor and the fitted dose part. Output: spell_id, customer_id, candidate_id, diseases, is_given_at_next_visit, sample_weight, prob, age_group.
    Used to tune the thresholds, in the fit of one process and in the assembly on the Mac of a model fitted on the cluster.
    """
    validation = dose_val[["spell_id", "customer_id", "candidate_id", "diseases", "is_given_at_next_visit", "sample_weight"]].copy()
    if len(dose_val):
        validation["prob"] = dose_part.probabilities(dose_pre.transform(dose_val))
        cust = customer.set_index("customer_id")
        births = pd.to_datetime(cust["birth_date"]).reindex(dose_val["customer_id"]).to_numpy()
        from schedpred import groups
        validation["age_group"] = groups.age_bin(pd.Series(births), pd.Series(pd.to_datetime(
            spells_used.set_index("spell_id")["end_date"]).reindex(dose_val["spell_id"]).to_numpy())).to_numpy()
    return validation


def fit_hazard_model(
    spells: pd.DataFrame, customer: pd.DataFrame, visits: pd.DataFrame, candidates: pd.DataFrame,
    cutoff: pd.Timestamp, no_visit_block_days: int = 7, seed: int = 0, C: float = 1.0,
    max_iter: int = 200, dose_feat: pd.DataFrame | None = None, stage_lines: list | None = None,
    open_state: pd.DataFrame | None = None,
) -> tuple[HazardModel, FitReport, pd.DataFrame]:
    """Fit both parts on the training spells and tune the thresholds on held-out customers.

    Input: the part-3 tables (spells with split, customer, visits, candidates), the cut-off date (required: the forecast origin), the block length
    of the no-visit days of the date part (7 or 14 days; see ``hazard_inputs.build_person_days``), the seed, the penalty C, the iteration limit, the rule of the no-visit draw ("random" or "rotation"), optional dose features and an optional list that
    receives one line per stage (``StageTimer``). Every customer of the training spells is used, so the
    fit is not biased by dropped customers: there is no customer share, and if memory is not enough the function stops with a MemoryError that names the
    stage, the rows and the columns. 15% of the customers (seeded hash of the id) are held out: scaling and both fits use the other 85%;
    the thresholds use the held-out dose rows. The dose part is fitted without class weights and without subsampling.
    Output: (HazardModel, FitReport, validation dose rows with prob, label and age group). The test year is
    never read: only spells with split == "train" are used.
    Example: 100 customers with 4 spells each give a model whose date part has a coefficient for each spline column.
    """
    inputs = prepare_date_part(spells, customer, visits, candidates, cutoff, no_visit_block_days, seed, dose_feat, stage_lines, open_state)
    date_pre, table, spells_used, feat, cand_used = inputs.date_pre, inputs.table, inputs.spells_used, inputs.feat, inputs.cand_used
    holdout, train_spells = inputs.holdout, inputs.train_spells
    date_part = fit_date_part(inputs.matrix, inputs.label, inputs.training_weight, C, max_iter, stage_lines)
    n_columns = inputs.matrix.shape[1]
    inputs.matrix = None  # free the matrix before the dose part
    stage = "dose rows"
    try:
        with _stage(stage_lines, stage):
            dose_rows = ph.build_candidate_rows(spells_used, feat, cand_used)
            is_val = dose_rows["customer_id"].map(holdout).fillna(False).to_numpy(dtype=bool)
            dose_train, dose_val = dose_rows[~is_val], dose_rows[is_val]  # customers are split first
        stage = "dose part: scaling and fit"
        with _stage(stage_lines, stage, len(dose_train)):
            dose_pre = ph.dose_preprocessor().fit(dose_train, dose_train["sample_weight"].to_numpy())
            dose_part = DosePartModel(C=C, max_iter=max_iter).fit(
                dose_pre.transform(dose_train), dose_train["is_given_at_next_visit"].to_numpy().astype(int), dose_train["sample_weight"].to_numpy())
    except MemoryError as error:
        raise _out_of_memory(stage) from error
    model = HazardModel(date_pre=date_pre, date_part=date_part, dose_pre=dose_pre, dose_part=dose_part)

    validation = validation_with_probabilities(dose_val, spells_used, customer, dose_pre, dose_part)
    if len(dose_val):
        model.thresholds, model.threshold_table, _frames = tune_thresholds(validation)
    else:
        model.thresholds = {"all": 0.5}
    report = FitReport(n_spells=int(len(train_spells[train_spells["split"] == "train"])), n_rows_full=inputs.n_rows_full,
                       n_rows_kept=int(len(table)), n_label1=int(table["label"].sum()), n_columns=n_columns,
                       customers_used_share=1.0, date_iterations=date_part.n_iter,
                       dose_iterations=dose_part.n_iter, n_dose_rows=int(len(dose_train)), n_dose_rows_full=int(len(dose_train)),
                       no_visit_weekday_check=inputs.weekday_check)
    return model, report, validation
