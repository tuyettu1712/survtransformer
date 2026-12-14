"""Tests of the chaining driver (module: evaluation, file evaluation_chain.py).

For now this file holds only the stubs of ``update_candidates`` and ``CustomerState`` that the
driver tests will use, so the driver can be tested without the regimen tables. The stubs follow
the data contract, clause 3.5: after a visit the given candidates leave the list, the next dose of
each regimen is added with a due date, and the state moves to the visit date. The real versions
are in due_dates.py; the driver tests switch to them in
one place, ``stub_update_candidates``.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from schedpred.due_dates import CustomerState

STUB_INTERVAL_DAYS = 30  # every stub regimen has this interval between doses
CANDIDATE_COLUMNS = ["candidate_id", "disease", "regimen_id", "dose_no", "candidate_kind", "has_open_planned_dose",
                     "due_date", "days_until_due_date"]


def stub_state(customer_id: str = "c1", step_date: str = "2025-10-31", last_visit: str = "2025-10-01",
               candidates: list[tuple] | None = None) -> CustomerState:
    """A small made-up customer state. Candidates are (candidate_id, disease, regimen_id, dose_no).

    Example: stub_state() has days_waited 30 and one candidate "c1#R1#2" (dose 2 of regimen 1, flu).
    """
    as_of_ts, last_ts = pd.Timestamp(step_date), pd.Timestamp(last_visit)
    rows = candidates if candidates is not None else [("c1#R1#2", "flu", 1, 2)]
    cand = pd.DataFrame([{"candidate_id": cid, "disease": dis, "regimen_id": reg, "dose_no": no,
                          "candidate_kind": "series_in_progress", "has_open_planned_dose": 0,
                          "due_date": last_ts + pd.Timedelta(days=STUB_INTERVAL_DAYS),
                          "days_until_due_date": STUB_INTERVAL_DAYS} for cid, dis, reg, no in rows],
                        columns=CANDIDATE_COLUMNS)
    visits = pd.DataFrame({"customer_id": [customer_id], "visit_date": [last_ts], "visit_index": [1],
                           "source": ["provider"], "is_entered_before_origin": [True]})
    return CustomerState(customer_id=customer_id, step_date=as_of_ts, birth_date=pd.Timestamp("2025-01-01"),
                         static={"sample_weight": 14.38}, visits=visits, last_provider_visit=last_ts,
                         days_waited=(as_of_ts - last_ts).days, candidates=cand)


def stub_update_candidates(state: CustomerState, visit_date, given_candidate_ids, regimen=None,
                           source: str = "provider") -> CustomerState:
    """Stub of update_candidates (clause 3.5). Pure: returns a new state.

    Input: state, visit date (on or after state.step_date), candidate ids given, regimen (ignored), source.
    Output: the given candidates removed; for each, the next dose of the same regimen is added, due
    visit_date + 30 days; step_date is visit_date; a provider visit resets days_waited to 0.
    Example: giving "c1#R1#2" on 2025-11-10 adds "c1#R1#3" due 2025-12-10.
    """
    visit_date = pd.Timestamp(visit_date)
    if visit_date < state.step_date:
        raise ValueError("a visit cannot be before step_date")
    given = state.candidates[state.candidates.candidate_id.isin(list(given_candidate_ids))]
    unknown = set(given_candidate_ids) - set(state.candidates.candidate_id)
    if unknown:
        raise ValueError(f"unknown candidate ids: {sorted(unknown)}")
    kept = state.candidates[~state.candidates.candidate_id.isin(list(given_candidate_ids))]
    nxt = given.drop_duplicates("candidate_id").copy()
    nxt["dose_no"] = nxt["dose_no"] + 1
    nxt["candidate_id"] = nxt.apply(lambda r: f"{state.customer_id}#R{r.regimen_id}#{r.dose_no}", axis=1)
    nxt["due_date"] = visit_date + pd.Timedelta(days=STUB_INTERVAL_DAYS)
    nxt["days_until_due_date"] = STUB_INTERVAL_DAYS
    visit_row = pd.DataFrame({"customer_id": [state.customer_id], "visit_date": [visit_date],
                              "visit_index": [len(state.visits) + 1], "source": [source],
                              "is_entered_before_origin": [False]})
    provider = source == "provider"
    return replace(
        state, step_date=visit_date, candidates=pd.concat([kept, nxt], ignore_index=True),
        visits=pd.concat([state.visits, visit_row], ignore_index=True),
        last_provider_visit=visit_date if provider else state.last_provider_visit,
        days_waited=0 if provider else state.days_waited + (visit_date - state.step_date).days)


def test_stub_state_has_open_waiting_spell():
    state = stub_state()
    assert state.days_waited == 30 and list(state.candidates.candidate_id) == ["c1#R1#2"]


def test_stub_update_moves_state_after_a_provider_visit():
    new = stub_update_candidates(stub_state(), "2025-11-10", ["c1#R1#2"], None)
    assert new.step_date == pd.Timestamp("2025-11-10") and new.days_waited == 0
    assert list(new.candidates.candidate_id) == ["c1#R1#3"]
    assert new.candidates.due_date.iloc[0] == pd.Timestamp("2025-12-10")
    assert len(new.visits) == 2 and not new.visits.is_entered_before_origin.iloc[-1]


def test_stub_update_is_pure_and_checks_input():
    state = stub_state()
    stub_update_candidates(state, "2025-11-10", ["c1#R1#2"], None)
    assert len(state.visits) == 1 and state.step_date == pd.Timestamp("2025-10-31")
    for args in (("2025-10-01", ["c1#R1#2"]), ("2025-11-10", ["nope"])):
        try:
            stub_update_candidates(state, *args)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_external_visit_keeps_the_waiting_spell_open():
    new = stub_update_candidates(stub_state(), "2025-11-10", ["c1#R1#2"], None, source="external")
    assert new.last_provider_visit == pd.Timestamp("2025-10-01") and new.days_waited == 40


# --- Tests of the chaining driver (src/schedpred/evaluation_chain.py) ------------------------------------

import numpy as np
import pytest

from schedpred import evaluation_chain as ec
from schedpred.evaluation import NextVisitPrediction


def fake_predict_next(days_since_previous_visit: int = 12, prob: float = 0.9):
    """A model that always predicts the visit exactly ``days_since_previous_visit`` after the state's day and every dose with ``prob``."""
    calls = []

    def predict(states):
        calls.append(len(states))
        haz = np.zeros((len(states), 731))
        for i, s in enumerate(states):
            haz[i, s.days_waited + days_since_previous_visit - 1] = 1.0
        rows = [(s.customer_id, c.candidate_id, c.disease, prob) for s in states for c in s.candidates.itertuples()]
        return NextVisitPrediction(np.array([s.customer_id for s in states]), haz,
                                   pd.DataFrame(rows, columns=["customer_id", "candidate_id", "disease", "prob"]))
    predict.calls = calls
    return predict


def test_sample_next_visit_day_hits_the_certain_day_and_no_visit_cell():
    h = np.zeros((2, 731))
    h[0, 11] = 1.0
    out = ec.sample_next_visit_day(h, np.array([5, 5]), np.random.default_rng(0))
    assert out[0] == 12 and np.isnan(out[1])


def test_median_chain_follows_the_dates_and_candidates():
    chain, counts = ec.chain_states([stub_state()], fake_predict_next(), None, 3, "median", pd.Timestamp("2026-10-31"),
                                    update_fn=stub_update_candidates)
    assert list(chain.visit_date) == list(pd.to_datetime(["2025-11-12", "2025-11-24", "2025-12-06"]))
    assert list(chain.chain_step) == [1, 2, 3] and set(chain.disease) == {"flu"}
    assert counts["n_hit_step_cap"] == 1 and counts["n_no_date_step1"] == 0


def test_chain_stops_at_the_horizon_and_counts_it():
    chain, counts = ec.chain_states([stub_state()], fake_predict_next(), None, 12, "median", pd.Timestamp("2025-11-20"),
                                    update_fn=stub_update_candidates)
    # the predicted visit after the horizon is kept (scored as day C) and the chain ends there
    assert len(chain) == 2 and counts["n_stopped_at_horizon"] == 1 and counts["n_hit_step_cap"] == 0
    assert list(chain.visit_date) == list(pd.to_datetime(["2025-11-12", "2025-11-24"]))


def test_monte_carlo_is_repeatable_and_shares_the_first_prediction():
    model = fake_predict_next(days_since_previous_visit=12, prob=0.5)
    a, ca = ec.monte_carlo_chains([stub_state()], model, None, 4, pd.Timestamp("2026-10-31"), 3, seed=1,
                                  update_fn=stub_update_candidates)
    b, _ = ec.monte_carlo_chains([stub_state()], fake_predict_next(12, 0.5), None, 4, pd.Timestamp("2026-10-31"), 3, seed=1,
                                 update_fn=stub_update_candidates)
    assert a.equals(b) and set(a.sample_k) <= {1, 2, 3, 4}
    assert model.calls[0] == 1 and ca["n_runs"] == 4
    assert list(a.columns) == ["model", "sample_k", "customer_id", "chain_step", "visit_date", "disease"]


def test_weekly_demand_mean_over_runs_and_standard_error():
    chain = pd.DataFrame({"sample_k": [1, 2], "customer_id": "c1", "chain_step": 1,
                          "visit_date": pd.to_datetime(["2025-11-05", "2025-11-06"]), "disease": "flu"})
    runs = ec.weekly_demand_by_run(chain, pd.Series({"c1": 1180.0}))
    assert runs.week_start.iloc[0] == pd.Timestamp("2025-11-03")
    runs.loc[runs.sample_k == 2, "doses"] = 1220.0
    out = ec.weekly_demand(runs, 2)
    assert out.doses.iloc[0] == pytest.approx(1200.0)
    actual = pd.DataFrame({"disease": ["flu"], "week_start": [pd.Timestamp("2025-11-03")], "doses": [1000.0]})
    se = ec.wape_standard_error(runs, actual, 2)
    assert se["wape_mean"] == pytest.approx(0.2) and se["standard_error"] == pytest.approx(0.02)
    assert not se["k_is_enough"]


def test_chain_paths_evaluation_with_the_oracle_chain():
    from schedpred import evaluation_synth as es

    truth = es.synthetic_truth(100, seed=2)
    rows = []
    for r in truth.itertuples():
        for k in (1, 2, 3):
            day, dis = getattr(r, f"visit_day_{k}"), getattr(r, f"diseases_{k}")
            if day == day and dis:
                rows += [(r.customer_id, k, pd.Timestamp("2025-10-31") + pd.Timedelta(days=int(day)), d) for d in dis]
    chain = pd.DataFrame(rows, columns=list(ec.CHAIN_COLUMNS))
    out = ec.evaluate_chain_paths(chain, truth, pd.Timestamp("2025-10-31"))
    assert out["chain_steps"].mae_censored.max() == pytest.approx(0.0)
    assert out["chain_dose_sets"].micro_f1.min() == pytest.approx(1.0)


def test_sample_mode_asks_for_the_dose_probabilities_at_the_sampled_day():
    seen = []

    def with_days(states, days):
        seen.append(list(days))
        rows = [(s.customer_id, c.candidate_id, c.disease, 1.0) for s in states for c in s.candidates.itertuples()]
        return NextVisitPrediction(np.array([s.customer_id for s in states]), np.zeros((len(states), 731)),
                                   pd.DataFrame(rows, columns=["customer_id", "candidate_id", "disease", "prob"]))

    chain, _ = ec.chain_states([stub_state()], fake_predict_next(12, 0.0), None, 2, "sample", pd.Timestamp("2026-10-31"),
                               rng=np.random.default_rng(0), update_fn=stub_update_candidates, predict_with_days=with_days)
    # the model itself gives probability 0 to every dose, but a visit always gets its most likely dose; the second call gives 1.0
    assert seen == [[42], [12]] and list(chain.chain_step) == [1, 2]


def test_sample_mode_keeps_only_the_candidates_above_the_threshold():
    def predict(states):
        haz = np.zeros((len(states), 731))
        for i, s in enumerate(states):
            haz[i, s.days_waited + 12 - 1] = 1.0
        rows = []
        for s in states:
            for c in s.candidates.itertuples():
                rows += [(s.customer_id, c.candidate_id, "flu", 0.9), (s.customer_id, c.candidate_id + "x", "hep", 0.2)]
        return NextVisitPrediction(np.array([s.customer_id for s in states]), haz,
                                   pd.DataFrame(rows, columns=["customer_id", "candidate_id", "disease", "prob"]))

    state = stub_state(candidates=[("c1#R1#2", "flu", 1, 2), ("c1#R1#2x", "hep", 1, 2)])
    chain, _ = ec.chain_states([state], predict, None, 1, "sample", pd.Timestamp("2026-10-31"), 0.5, np.random.default_rng(0),
                               stub_update_candidates)
    assert set(chain.disease) == {"flu"}


def test_threshold_function_reads_the_thresholds_of_the_model():
    state = stub_state()  # born 2025-01-01, step_date 2025-10-31: 9 months old: age group "9-12m"
    assert ec.threshold_function({"all": 0.9, "9-12m": 0.4})(state) == 0.4
    assert ec.threshold_function({"all": 0.9, "2-4y": 0.4})(state) == 0.9
    assert ec.threshold_function(None, default=0.5)(state) == 0.5


def test_a_predicted_visit_with_no_candidate_dose_keeps_its_date():
    state = stub_state(candidates=[])
    predict = fake_predict_next(12, 0.9)
    chain, counts = ec.chain_states([state], predict, None, 3, "median", pd.Timestamp("2026-10-31"), update_fn=stub_update_candidates)
    assert len(chain) == 1 and chain.visit_date.iloc[0] == pd.Timestamp("2025-11-12") and chain.disease.isna().iloc[0]
    out = ec.evaluate_chain_paths(chain, pd.DataFrame({
        "customer_id": ["c1"], "sample_weight": [1.0], "visit_day_1": [12.0], "visit_day_2": [np.nan], "visit_day_3": [np.nan],
        "diseases_1": [("flu",)], "diseases_2": [None], "diseases_3": [None]}), pd.Timestamp("2025-10-31"))
    assert out["chain_steps"].n_without_prediction.iloc[0] == 0 and out["chain_steps"].mae_censored.iloc[0] == 0
    assert out["chain_dose_sets"].micro_recall.iloc[0] == 0.0  # the empty predicted set misses the true flu dose


# --- the level alpha of the predicted day, the dose probabilities at that day, the doses drawn once, the no-date counts ---

from schedpred import evaluation_metrics as em


def test_visit_day_at_level_0_5_0_6_0_7_and_no_day_731():
    h = np.full((1, 731), 0.1)
    assert [em.visit_day_at_level(h, np.array([0]), a)[0] for a in (0.5, 0.6, 0.7)] == [7, 9, 12]
    assert em.median_visit_day(h, np.array([0]))[0] == 7  # the old name is the level 0.5
    with pytest.raises(ValueError):
        em.visit_day_at_level(h, np.array([0]), 0.4)
    none = np.zeros((1, 731))
    assert np.isnan(em.visit_day_at_level(none, np.array([0]), 0.5)[0])  # no day 731: the customer has no predicted visit


def _two_candidate_state():
    return stub_state(candidates=[("c1#R1#2", "flu", 1, 2), ("c1#R2#1", "polio", 2, 1)])


def _prediction_with(states, probs_by_disease):
    haz = np.zeros((len(states), 731))
    for i, s in enumerate(states):
        haz[i, s.days_waited + 15 - 1] = 1.0
    rows = [(s.customer_id, c.candidate_id, c.disease, probs_by_disease[c.disease]) for s in states for c in s.candidates.itertuples()]
    return NextVisitPrediction(np.array([s.customer_id for s in states]), haz,
                               pd.DataFrame(rows, columns=["customer_id", "candidate_id", "disease", "prob"]))


def test_baby_a_example_the_point_chain_uses_the_probabilities_at_the_predicted_day_not_at_the_step_start():
    start = {"flu": 0.2, "polio": 0.9}   # at the start of the step the flu dose is not yet due
    at_day = {"flu": 0.8, "polio": 0.1}  # on the predicted day it is due and the polio dose is not
    predict = lambda states: _prediction_with(states, start)
    with_days = lambda states, days: _prediction_with(states, at_day)
    without, _ = ec.chain_states([_two_candidate_state()], predict, None, 1, "median", pd.Timestamp("2026-10-31"), 0.5,
                                 update_fn=stub_update_candidates)
    fixed, _ = ec.chain_states([_two_candidate_state()], predict, None, 1, "median", pd.Timestamp("2026-10-31"), 0.5,
                               update_fn=stub_update_candidates, predict_with_days=with_days)
    assert set(without.disease) == {"polio"} and set(fixed.disease) == {"flu"}


def test_a_6_in_1_dose_is_drawn_once_with_the_mean_probability_of_its_diseases():
    ids = [f"c1#six{i}" for i in range(3)] + ["c1#other"]
    cand = pd.DataFrame({"candidate_id": ids, "candidate_kind": "series_in_progress", "regimen_id": [1, 1, 1, 2],
                         "product_id": [10, 10, 10, 20], "reference_dose_id": ["p#2", "p#2", "p#2", "q#1"]})
    probs = pd.DataFrame({"customer_id": "c1", "candidate_id": ids, "disease": ["a", "b", "c", "d"], "prob": [0.9, 0.5, 0.7, 0.99]})
    rng = np.random.default_rng(5)
    drawn = [set(ec._pick_doses(probs, "sample", 0.5, rng, cand)) for _ in range(4000)]
    six = set(ids[:3])
    assert all(len(d & six) in (0, 3) for d in drawn)  # never half a dose
    share = np.mean([len(d & six) == 3 for d in drawn])
    assert 0.66 < share < 0.74  # the mean probability of the three diseases is 0.7


def test_no_date_customers_are_counted_at_every_step_and_never_get_day_731():
    def predict(states):
        haz = np.zeros((len(states), 731))
        for i, s in enumerate(states):
            if s.customer_id != "c3" and s.days_waited > 0:  # a customer who has just visited has no predicted visit
                haz[i, s.days_waited + 11] = 1.0
        rows = [(s.customer_id, c.candidate_id, c.disease, 0.9) for s in states for c in s.candidates.itertuples()]
        return NextVisitPrediction(np.array([s.customer_id for s in states]), haz,
                                   pd.DataFrame(rows, columns=["customer_id", "candidate_id", "disease", "prob"]))
    states = [stub_state("c1", candidates=[("c1#R1#2", "flu", 1, 2)]), stub_state("c2", candidates=[("c2#R1#2", "flu", 1, 2)]),
              stub_state("c3", candidates=[("c3#R1#2", "flu", 1, 2)])]
    chain, counts = ec.chain_states(states, predict, None, 3, "median", pd.Timestamp("2026-10-31"), update_fn=stub_update_candidates)
    assert counts["n_no_date_by_step"] == {1: 1, 2: 2} and counts["n_no_date_step1"] == 1
    assert set(chain.customer_id) == {"c1", "c2"} and (chain.visit_date < pd.Timestamp("2026-10-31")).all()
    mc, total = ec.monte_carlo_chains(states, predict, None, 3, pd.Timestamp("2026-10-31"), 3, seed=2, update_fn=stub_update_candidates)
    assert total["n_no_date_by_step"] == {1: 3, 2: 6}  # summed over the 3 runs


def test_threshold_set_b_is_tuned_at_the_predicted_day_for_each_alpha():
    states = [stub_state(f"c{i}", candidates=[(f"c{i}#R1#2", "flu", 1, 2), (f"c{i}#R2#1", "polio", 2, 1)]) for i in range(6)]
    held = pd.DataFrame({"customer_id": [s.customer_id for s in states], "age_bin": "0-3m",
                         "diseases_1": [("flu",)] * 6, "sample_weight": 1.0})
    calls = []

    def with_days(sts, days):
        calls.append(list(days))
        return _prediction_with(sts, {"flu": 0.8, "polio": 0.3})
    predict = lambda sts: _prediction_with(sts, {"flu": 0.2, "polio": 0.9})
    table, common, counts = ec.tune_predicted_day_thresholds(states, predict, held, 0.5, with_days)
    assert counts["n_no_date"] == 0 and counts["visit_day_level"] == 0.5 and len(calls) == 1 and len(calls[0]) == 6
    assert 0.3 < common <= 0.8  # the flu doses (0.8) are kept and the polio doses (0.3) are not, at the predicted day


def test_thresholds_as_dict_keeps_only_the_groups_with_their_own_threshold():
    table = pd.DataFrame({"age_bin": ["0-3m", "3-6m"], "threshold": [0.35, 0.4], "uses_common_threshold": [False, True]})
    assert ec.thresholds_as_dict(table, 0.4) == {"all": 0.4, "0-3m": 0.35}


# evaluation_run.py with both model kinds (hazard and CQ-SurvFormer) on the synthetic data


def _load_evaluation_script():
    import importlib.util

    from schedpred import config

    spec = importlib.util.spec_from_file_location("evaluation_run_script", config.PROJECT_ROOT / "scripts" / "evaluation_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def chain_models(synthetic, tmp_path_factory):
    """The tables of the synthetic data, a saved hazard model and a short CQ-SurvFormer run with its shard folder."""
    import torch

    from schedpred import config, hazard, preprocess_inputs as pi
    from schedpred import survformer as sf, survformer_data as sd, survformer_sequence as ps, survformer_training as st

    origin, train_start, data_end = config.FORECAST_ORIGIN, config.TRAIN_START, config.DATA_END
    p3 = pi.build_all(synthetic, origin, train_start, data_end)
    tables = {**synthetic, **p3}
    root = tmp_path_factory.mktemp("chain_models")
    model, _report, _validation = hazard.fit_hazard_model(p3["spells"], synthetic["customer"], p3["visits"], p3["candidates"],
                                                          cutoff=origin, no_visit_block_days=7, seed=0)
    model.save(root / "hazard")
    d = ps.build_sequences(p3["visits"], p3["spells"], p3["candidates"], synthetic["customer"], p3["vaccine_disease"], origin, train_start)
    shards = root / "shards"
    sd.save_shards(shards, d.arrays, ps.manifest_of(d, origin, train_start), d.vocab.to_dict(), ps.build_calendar_daily())
    arrays, manifest, _vocab, calendar = sd.load_shards(shards)
    v = manifest["vocab_sizes"]
    cfg = sf.SurvFormerConfig(d_model=16, n_layers=1, n_heads=2, d_ff=32, n_diseases=v["diseases"], n_products=v["products"],
                              n_regimens=v["regimens"], n_gap_tokens=manifest["n_gap_tokens"])
    torch.manual_seed(0)
    st.train(sf.SurvFormer(cfg, calendar), arrays, st.TrainSettings(epochs=1, batch_size=128, max_steps_per_epoch=5), root / "run", "cpu",
             log=lambda *_: None)
    return tables, root


def _arguments(root, kind, out_dir, alphas):
    import argparse

    model_dir = root / ("hazard" if kind == "hazard" else "run")
    return argparse.Namespace(chain_model_kind=kind, chain_model_dir=str(model_dir), shards_dir=str(root / "shards") if kind == "survformer" else None,
                              thresholds_b_dir=str(out_dir), alphas=alphas)


@pytest.mark.parametrize("kind", ["hazard", "survformer"])
def test_threshold_set_b_is_tuned_with_both_model_kinds(chain_models, kind, tmp_path):
    import json

    tables, root = chain_models
    script = _load_evaluation_script()
    script.tune_thresholds_b_mode(_arguments(root, kind, tmp_path, [0.5, 0.6, 0.7]), tables, "synthetic")
    for alpha in (0.5, 0.6, 0.7):
        thresholds = json.loads((tmp_path / f"thresholds_b_predicted_day_alpha_{alpha}.json").read_text())
        assert "all" in thresholds and all(0 < t <= 1 for t in thresholds.values())
    record = json.loads((tmp_path / "tuning_b_settings.json").read_text())
    assert record["dev_customers"] > 0 and set(record["alphas"]) == {"0.5", "0.6", "0.7"}
    assert all(r["n_dev_customers"] == record["dev_customers"] and "common_threshold" in r for r in record["alphas"].values())
    (tmp_path / "again").mkdir()
    script.tune_thresholds_b_mode(_arguments(root, kind, tmp_path / "again", [0.5]), tables, "synthetic")
    again = (tmp_path / "again" / "thresholds_b_predicted_day_alpha_0.5.json").read_text()
    assert again == (tmp_path / "thresholds_b_predicted_day_alpha_0.5.json").read_text()  # the same alpha twice gives the same file


def test_the_hazard_kind_loads_the_model_as_before_and_survformer_needs_the_shards(chain_models):
    import argparse

    from schedpred import config, hazard, preprocess_inputs as pi

    tables, root = chain_models
    script = _load_evaluation_script()
    predict_next, with_days = script.load_chain_model(_arguments(root, "hazard", root, [0.5]))
    states = pi.build_states(tables, config.FORECAST_ORIGIN, config.TRAIN_START, config.DATA_END)[:5]
    direct = hazard.HazardModel.load(root / "hazard")
    days = np.array([10, 30, 60, 120, 300])
    np.testing.assert_allclose(predict_next(states).hazards, direct.predict_next(states).hazards)
    key = ["customer_id", "candidate_id"]
    got = with_days(states, days).dose_probs.sort_values(key).reset_index(drop=True)
    want = direct.predict_next(states, visit_days=days).dose_probs.sort_values(key).reset_index(drop=True)
    np.testing.assert_allclose(got.prob, want.prob)
    with pytest.raises(SystemExit, match="--shards-dir"):
        script.load_chain_model(argparse.Namespace(chain_model_kind="survformer", chain_model_dir=str(root / "run"), shards_dir=None))


def _chain_arguments(root, **extra):
    import argparse

    base = dict(source="synthetic", chain_name="parts", merge_demand=None, merge_median=None, chain_model_kind="hazard",
                chain_model_dir=str(root / "hazard"), shards_dir=None, chain_customers=None, chain_parts=None, chain_part=None,
                thresholds_b_file=None, visit_day_level=0.5, mc_dose_choice="sample", skip_median=False, skip_mc=True, mc_customers=None)
    return argparse.Namespace(**{**base, **extra})


def test_the_median_path_cut_into_parts_and_merged_equals_one_process(chain_models, tmp_path, monkeypatch):
    import json

    from schedpred import config

    tables, root = chain_models
    script = _load_evaluation_script()
    monkeypatch.setattr(config, "RESEARCH_PROJECT_ROOT", tmp_path)
    results = tmp_path / "experiments" / "results"
    script.run_chain_mode(_chain_arguments(root), tables, "synthetic")
    single = max(results.iterdir(), key=lambda f: f.stat().st_mtime_ns)
    parts = []
    for k in (1, 2, 3):
        script.run_chain_mode(_chain_arguments(root, chain_parts=3, chain_part=k), tables, "synthetic")
        parts.append(max(results.iterdir(), key=lambda f: f.stat().st_mtime_ns))
        assert not (parts[-1] / "chain_steps.csv").exists()  # a part computes no metrics
    ids = [json.loads((p / "settings.json").read_text())["state_customer_ids"] for p in parts]
    assert not set(ids[0]) & set(ids[1]) and not set(ids[1]) & set(ids[2]) and ids[0][-1] < ids[1][0] < ids[2][0]
    script.run_chain_mode(_chain_arguments(root, chain_model_dir=None, merge_median=[str(p) for p in reversed(parts)]), tables, "synthetic")
    merged = max(results.iterdir(), key=lambda f: f.stat().st_mtime_ns)
    pd.testing.assert_frame_equal(pd.read_parquet(merged / "predictions" / "chain_median.parquet"),
                                  pd.read_parquet(single / "predictions" / "chain_median.parquet"))
    for name in ("chain_steps.csv", "chain_dose_sets.csv"):
        assert (merged / name).read_bytes() == (single / name).read_bytes(), name
    one, together = json.loads((single / "settings.json").read_text()), json.loads((merged / "settings.json").read_text())
    assert together["customers_in_median_path"] == one["customers_in_median_path"]
    assert together["chain_counts"] == json.loads(json.dumps(script.merge_counts([one["chain_counts"]])))
    with pytest.raises(SystemExit, match="parts 1 to 3"):  # a missing part is refused
        script.run_chain_mode(_chain_arguments(root, chain_model_dir=None, merge_median=[str(p) for p in parts[:2]]), tables, "synthetic")
    with pytest.raises(SystemExit, match="each once"):  # the same part twice is refused
        script.run_chain_mode(_chain_arguments(root, chain_model_dir=None, merge_median=[str(parts[0]), str(parts[0]), str(parts[2])]),
                              tables, "synthetic")


def test_monte_carlo_on_the_tables_of_its_customers_only_equals_the_run_on_every_customer(chain_models, tmp_path, monkeypatch):
    from schedpred import config

    tables, root = chain_models
    script = _load_evaluation_script()
    monkeypatch.setattr(config, "RESEARCH_PROJECT_ROOT", tmp_path)
    results = tmp_path / "experiments" / "results"
    mc = dict(skip_median=True, skip_mc=False, mc_customers=15, mc_runs=2, mc_first_run=1, demand_extra=None)
    script.run_chain_mode(_chain_arguments(root, **mc), tables, "synthetic")
    every = max(results.iterdir(), key=lambda f: f.stat().st_mtime_ns)
    ids = script.chain_customer_ids(tables, None)
    keep = set(script.mc_customer_ids(ids, 15))
    assert len(keep) == 15
    few = dict(tables)  # what load_tables reads with customer_ids: the rows of the Monte Carlo customers only
    for name in ("customer", "dose_history", "visits", "spells"):
        few[name] = tables[name][tables[name].customer_id.isin(keep)].reset_index(drop=True)
    few["candidates"] = tables["candidates"][tables["candidates"].spell_id.isin(few["spells"].spell_id)].reset_index(drop=True)
    script.run_chain_mode(_chain_arguments(root, chain_ids=ids, **mc), few, "synthetic")
    only = max(results.iterdir(), key=lambda f: f.stat().st_mtime_ns)
    assert only != every
    for name in ("predictions/chain_samples.parquet", "demand_runs.csv", "demand_weekly.csv", "demand_wape.csv"):
        assert (only / name).read_bytes() == (every / name).read_bytes(), name


def test_chain_part_ids_cut_the_sorted_ids_into_contiguous_parts():
    script = _load_evaluation_script()
    assert script.chain_part_ids(["c", "a", "e", "b", "d"], 1, 2) == ["a", "b", "c"]
    assert script.chain_part_ids(["c", "a", "e", "b", "d"], 2, 2) == ["d", "e"]
    ids = [f"k{i:03d}" for i in range(10)]
    assert sum((script.chain_part_ids(ids, k, 3) for k in (1, 2, 3)), []) == ids
    with pytest.raises(SystemExit):
        script.chain_part_ids(ids, 4, 3)
