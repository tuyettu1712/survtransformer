import numpy as np
import pandas as pd
import pytest

from schedpred.evaluation import NextVisitPrediction


def _probs(customers=("c1",)):
    return pd.DataFrame({"customer_id": list(customers), "candidate_id": ["d1"] * len(customers),
                         "disease": ["flu"] * len(customers), "prob": [0.7] * len(customers)})


def test_valid_prediction_and_survival():
    pred = NextVisitPrediction(np.array(["c1", "c2"]), np.full((2, 731), 0.01), _probs(("c1",)))
    assert pred.n_customers == 2
    assert pred.survival()[0, 29] == pytest.approx(0.99 ** 30)


def test_customer_without_dose_rows_is_allowed():
    empty = _probs(()).iloc[0:0]
    NextVisitPrediction(np.array(["c1"]), np.zeros((1, 731)), empty)


@pytest.mark.parametrize("bad", [np.zeros((2, 730)), np.full((2, 731), 1.5), np.full((2, 731), np.nan)])
def test_bad_hazards_are_rejected(bad):
    with pytest.raises(ValueError):
        NextVisitPrediction(np.array(["c1", "c2"]), bad, _probs())


def test_duplicate_ids_and_unknown_customers_are_rejected():
    with pytest.raises(ValueError):
        NextVisitPrediction(np.array(["c1", "c1"]), np.zeros((2, 731)), _probs())
    with pytest.raises(ValueError):
        NextVisitPrediction(np.array(["c1"]), np.zeros((1, 731)), _probs(("c9",)))


def test_dose_probs_needs_columns_and_valid_probs():
    with pytest.raises(ValueError):
        NextVisitPrediction(np.array(["c1"]), np.zeros((1, 731)), _probs().drop(columns="prob"))
    bad = _probs()
    bad["prob"] = 2.0
    with pytest.raises(ValueError):
        NextVisitPrediction(np.array(["c1"]), np.zeros((1, 731)), bad)


def test_oracle_and_random_on_synthetic_world(tmp_path):
    from schedpred import evaluation as ev
    from schedpred import evaluation_synth as es

    truth = es.synthetic_truth(600, seed=5)
    oracle = ev.evaluate_run(tmp_path / "oracle", es.synthetic_prediction(truth, "oracle"), truth, {"all": 0.5}, n_resamples=20)
    assert oracle["timing"].auc.min() == pytest.approx(1.0)
    assert oracle["timing"].brier.max() < 1e-9
    assert oracle["dose_sets"].micro_f1.iloc[0] > 0.95
    assert oracle["chain_step"].mae_observed.iloc[0] == pytest.approx(0.0)
    assert (tmp_path / "oracle" / "metrics" / "timing.csv").exists()
    assert (oracle["groups"].group == "(not computed)").any()
    assert {"auc_90", "auc_365", "brier_90", "brier_365", "micro_f1", "chain_step1_mae_censored"} <= set(oracle["groups"].columns)
    big = oracle["groups"][oracle["groups"].n_customers >= 30].dropna(subset=["auc_365"])
    assert (big.auc_365 > 0.99).all() and (big.micro_f1 > 0.9).all()
    rand = ev.evaluate_run(tmp_path / "random", es.synthetic_prediction(truth, "random"), truth, {"all": 0.5}, n_resamples=20)
    assert 0.35 < rand["timing"].auc.mean() < 0.65
    noise = ev.evaluate_run(tmp_path / "noise", es.synthetic_prediction(truth, "noise"), truth, {"all": 0.5}, n_resamples=20)
    assert rand["timing"].auc.mean() < noise["timing"].auc.mean() < 1.0


def test_missing_prediction_raises():
    from schedpred import evaluation as ev
    from schedpred import evaluation_synth as es

    truth = es.synthetic_truth(20, seed=1)
    pred = es.synthetic_prediction(truth.iloc[:10].reset_index(drop=True), "oracle")
    with pytest.raises(ValueError):
        ev.align(pred, truth)


def test_demand_wape_by_horizon():
    from schedpred import evaluation as ev

    weeks = pd.to_datetime(["2025-11-03", "2025-11-10", "2025-11-17"])
    actual = pd.DataFrame({"disease": "flu", "week_start": weeks, "doses": [100, 120, 80]})
    forecast = pd.DataFrame({"disease": "flu", "week_start": weeks, "doses": [90, 130, 100]})
    out = ev.evaluate_demand(forecast, actual, pd.Timestamp("2025-10-31"))
    assert out.wape.iloc[0] == pytest.approx(40 / 300)


def _held(n_customers, doses_each):
    diseases = ["flu", "hep", "mea", "hpv", "tet"][:doses_each]
    return pd.DataFrame({"customer_id": [f"c{i}" for i in range(n_customers)], "age_bin": "0-1m",
                         "diseases_1": [tuple(diseases)] * n_customers, "sample_weight": 1.0})


def _probs_for(held):
    rows = [(r.customer_id, f"{r.customer_id}_{d}", d, 0.9) for r in held.itertuples() for d in r.diseases_1]
    return pd.DataFrame(rows, columns=["customer_id", "candidate_id", "disease", "prob"])


@pytest.mark.parametrize("n_customers, doses_each, own", [(25, 2, True), (24, 2, False), (20, 3, True), (19, 3, False), (25, 1, False)])
def test_threshold_rule_boundaries_of_50_doses_and_20_customers(n_customers, doses_each, own):
    from schedpred import evaluation as ev

    # 25 x 2 = 50 doses from 25 customers: own; 24 x 2 = 48 doses: common; 20 x 3 = 60 doses from 20 customers: own;
    # 19 customers: common even with 57 doses; 25 x 1 = 25 doses: common
    held = _held(n_customers, doses_each)
    table, common = ev.select_dose_thresholds(held, _probs_for(held))
    assert bool(table.iloc[0].uses_common_threshold) is (not own)
    assert 0.0 < common < 1.0


def test_exactly_50_doses_and_exactly_20_customers_count():
    from schedpred import evaluation as ev

    held = pd.concat([_held(20, 2), _held(10, 1).assign(customer_id=lambda d: "x" + d.customer_id)], ignore_index=True)
    held["age_bin"] = ["0-1m"] * 20 + ["1-2m"] * 10
    table, _ = ev.select_dose_thresholds(held, _probs_for(held))
    t = table.set_index("age_bin")
    assert t.loc["0-1m", "n_positive_doses"] == 40 and t.loc["0-1m", "uses_common_threshold"]
    held2 = pd.concat([_held(25, 2)], ignore_index=True)
    assert not ev.select_dose_thresholds(held2, _probs_for(held2))[0].iloc[0].uses_common_threshold


def test_dose_sets_use_the_thresholds_of_the_model_and_all_test_customers():
    from schedpred import evaluation as ev
    from schedpred import evaluation_synth as es

    truth = es.synthetic_truth(800, seed=3)
    pred = es.synthetic_prediction(truth, "oracle")
    out = ev.evaluate_dose_sets(pred, truth, {"all": 0.5, "0-1m": 0.95})
    assert set(out) == {"dose_sets", "dose_sets_common_threshold", "dose_thresholds"}
    n_first = int(truth.visit_day_1.notna().sum())
    assert out["dose_sets"].n_visits_scored.iloc[0] == n_first  # every test customer with a true first visit, no held-out part
    assert out["dose_thresholds"].iloc[-1].age_bin == "(common)" and out["dose_thresholds"].iloc[-1].threshold == 0.5
    assert out["dose_sets_common_threshold"].micro_f1.iloc[0] > 0.9
    # the true diseases have probability 0.9: a group threshold of 0.95 removes them for that group, so its score is lower
    assert out["dose_sets"].micro_f1.iloc[0] < out["dose_sets_common_threshold"].micro_f1.iloc[0] or not (truth.age_bin == "0-1m").any()
    with pytest.raises(ValueError):
        ev.evaluate_dose_sets(pred, truth, {"0-1m": 0.5})


def test_threshold_grid_reaches_0_99_with_a_finer_step_above_0_9():
    from schedpred import evaluation as ev

    grid = list(ev.THRESHOLD_GRID)
    assert grid[0] == 0.05 and grid[-1] == 0.99 and 0.9 in grid and 0.91 in grid and 0.95 in grid and 0.93 in grid and 0.92 in grid
    assert 0.55 in grid and 0.56 not in grid


def test_sample_scale_is_the_customers_drawn_not_the_customers_with_a_spell(monkeypatch, tmp_path):
    from schedpred import config, evaluation as ev

    base = tmp_path / "processed"
    (base / "part3_sample_4").mkdir(parents=True)
    ids = [f"c{i}" for i in range(100)]
    frames = {
        "customer": pd.DataFrame({"customer_id": ids}), "dose_history": pd.DataFrame({"customer_id": ids}),
        "regimen": pd.DataFrame({"regimen_id": [1]}), "calendar_week": pd.DataFrame({"week_start": ["2025-01-06"]}),
        "weekly_doses": pd.DataFrame({"week_start": ["2025-01-06"]}), "vaccine_disease": pd.DataFrame({"vaccine_id": [1]}),
        "visits": pd.DataFrame({"customer_id": ["c0"]}), "spells": pd.DataFrame({"customer_id": ["c0", "c1", "c2"], "spell_id": ["s0", "s1", "s2"]}),
        "candidates": pd.DataFrame({"spell_id": ["s"]})}
    monkeypatch.setattr(config, "PROCESSED_DIR", base)
    frames["customer"].to_parquet(base / "customer.parquet", index=False)
    monkeypatch.setattr(ev, "read_table", lambda folder, name, filters=None: frames[name])
    tables, _ = ev.load_tables("real", 4)
    assert tables["sample_scale"] == 25.0  # 100 customers / 4 drawn, although only 3 have a spell
    tables, _ = ev.load_tables("real", 4, customer_ids=["c0"])
    assert tables["sample_scale"] == 25.0  # the same when only some customers are read


def test_paired_comparison_of_models_against_a_reference():
    from schedpred import evaluation as ev
    from schedpred import evaluation_synth as es

    truth = es.synthetic_truth(500, seed=4)
    preds = {"oracle": es.synthetic_prediction(truth, "oracle"), "random": es.synthetic_prediction(truth, "random"),
             "noise": es.synthetic_prediction(truth, "noise")}
    thr = {k: {"all": 0.5} for k in preds}
    out = ev.compare_models(preds, thr, truth, "random", n_resamples=30)
    assert set(out.kind) == {"model", "difference to random"}
    diff = out[(out.metric == "auc_365d") & (out.model == "oracle") & out.kind.str.startswith("difference")].iloc[0]
    assert diff.estimate > 0.3 and diff.ci_low > 0  # the oracle is far above the random reference in every resample
    assert set(out.metric) >= {"auc_30d", "brier_90d", "micro_f1"}
    with pytest.raises(ValueError):
        ev.compare_models(preds, thr, truth, "nobody", n_resamples=2)


def test_read_table_keeps_the_nullable_column_types(tmp_path):
    from schedpred import evaluation as ev

    df = pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int64"), "b": pd.array([True, None, False], dtype="boolean"),
                       "c": pd.array(["x", None, "z"], dtype="string"), "d": [1.5, 2.5, 3.5]})
    df.to_parquet(tmp_path / "t.parquet", index=False)
    out = ev.read_table(tmp_path, "t")
    assert str(out.a.dtype) == "Int64" and str(out.b.dtype) == "boolean" and str(out.c.dtype) == "string"
    assert out.a.isna().tolist() == [False, True, False]


def test_disease_sets_are_sets_for_the_pandas_string_type():
    from schedpred import evaluation as ev

    probs = pd.DataFrame({"customer_id": pd.array(["a", "a", "b"], dtype="string"), "candidate_id": ["x", "y", "z"],
                          "disease": pd.array(["flu", "hep", "flu"], dtype="string"), "prob": [0.9, 0.2, 0.9]})
    sets = ev.disease_sets(probs, ["a", "b", "c"], 0.5)
    assert sets == [{"flu"}, {"flu"}, set()] and all(isinstance(s, set) for s in sets)


# --- the fuller disease-level tables (module evaluation) ------------------------------------------------

def _small_truth_and_prediction():
    truth = pd.DataFrame({"customer_id": ["a", "b", "c", "d"], "sample_weight": [1.0, 2.0, 1.0, 1.0], "age_bin": "0-3m",
                          "visit_day_1": [10.0, 20.0, np.nan, 30.0], "days_waited_at_origin": 0, "time_day": [10, 20, 365, 30],
                          "event": [1, 1, 0, 1], "diseases_1": [("flu",), ("flu", "polio"), None, ("polio",)]})
    rows = [("a", "a#flu", "flu", 0.9), ("a", "a#polio", "polio", 0.2), ("b", "b#flu", "flu", 0.8), ("b", "b#polio", "polio", 0.7),
            ("d", "d#flu", "flu", 0.6), ("d", "d#polio", "polio", 0.4)]
    hazards = np.full((4, 731), 0.01)
    return truth, NextVisitPrediction(truth.customer_id.to_numpy(), hazards,
                                      pd.DataFrame(rows, columns=["customer_id", "candidate_id", "disease", "prob"]))


def test_dose_pairs_and_the_confusion_matrix():
    from schedpred import evaluation as ev

    truth, pred = _small_truth_and_prediction()
    pairs = ev.dose_pairs(pred, truth)
    assert len(pairs) == 6 and pairs.label.sum() == 4 and "c" not in set(pairs.customer_id)  # c has no visit: not scored
    out = ev.evaluate_dose_metrics(pred, truth, {"all": 0.5}, n_resamples=20, cindex_resamples=5)
    c = out["dose_confusion"].iloc[0]
    # at 0.5: a-flu hit, a-polio no, b-flu hit, b-polio hit, d-flu (false), d-polio (miss)
    assert (c.true_positive, c.false_positive, c.false_negative, c.true_negative) == (3, 1, 1, 1)
    assert c.weighted_true_positive == 1.0 + 2.0 + 2.0
    assert set(out["dose_by_disease"].disease) == {"flu", "polio"}
    assert {"pr_auc", "roc_auc", "log_loss", "calibration_error", "micro_f1"} == set(out["dose_metrics"].metric)
    assert (out["dose_metrics"].n_resamples == 20).all() and out["c_index"].n_customers.iloc[0] == 4


def test_dose_metrics_by_vaccine_group_and_oracle():
    from schedpred import evaluation as ev
    from schedpred import evaluation_synth as es

    truth, pred = _small_truth_and_prediction()
    groups = pd.Series(["infant series", "seasonal", "infant series", "seasonal", "infant series", "seasonal"],
                       index=pd.MultiIndex.from_tuples([("a", "flu"), ("a", "polio"), ("b", "flu"), ("b", "polio"), ("d", "flu"), ("d", "polio")],
                                                       names=["customer_id", "disease"]))
    out = ev.evaluate_dose_metrics(pred, truth, {"all": 0.5}, groups, 10, cindex_resamples=3)
    assert set(out["dose_by_vaccine_group"].vaccine_group) == {"infant series", "seasonal"}
    synthetic = es.synthetic_truth(300)
    oracle = ev.evaluate_dose_metrics(es.synthetic_prediction(synthetic, "oracle"), synthetic, {"all": 0.5}, n_resamples=10, cindex_resamples=3)
    assert oracle["dose_metrics"].set_index("metric").loc["pr_auc", "estimate"] == pytest.approx(1.0)


def test_timing_is_also_reported_without_the_customers_whose_visit_is_beyond_730_days(tmp_path):
    from schedpred import evaluation as ev
    from schedpred import evaluation_synth as es

    truth = es.synthetic_truth(300)
    truth.loc[truth.index[:20], "is_visit_beyond_730_days"] = 1
    out = ev.evaluate_run(tmp_path / "run", es.synthetic_prediction(truth, "noise"), truth, {"all": 0.5}, n_resamples=10, cindex_resamples=3)
    assert "timing_without_visit_beyond_730_days" in out and "chain_step_without_visit_beyond_730_days" in out
    assert out["chain_step"].n_customers.iloc[0] == 300 and out["chain_step_without_visit_beyond_730_days"].n_customers.iloc[0] == 280


def test_macro_metrics_and_paired_comparison_of_two_models():
    from schedpred import evaluation as ev
    from schedpred import evaluation_synth as es

    truth = es.synthetic_truth(300)
    good, bad = es.synthetic_prediction(truth, "oracle"), es.synthetic_prediction(truth, "random")
    out = ev.evaluate_dose_metrics(good, truth, {"all": 0.5}, n_resamples=10, cindex_resamples=3)
    macro = out["dose_macro"].iloc[0]
    assert macro.n_diseases == 5 and macro.macro_pr_auc == pytest.approx(1.0)  # each disease on its own, then the mean
    cmp = ev.compare_dose_metrics({"good": good, "bad": bad}, {"good": {"all": 0.5}, "bad": {"all": 0.5}}, truth, "bad", n_resamples=15)
    d = cmp[(cmp.metric == "pr_auc") & (cmp.kind == "difference to bad")].iloc[0]
    assert d["name"] == "good" and d.estimate > 0 and d.ci_low > 0 and d.n_resamples == 15
    assert set(cmp.metric) == {"pr_auc", "log_loss", "micro_f1"}


def test_dose_set_metrics_count_a_6_in_1_dose_as_one_dose():
    from schedpred import evaluation as ev

    truth = pd.DataFrame({"customer_id": ["a", "b"], "sample_weight": [1.0, 3.0], "age_bin": "0-3m", "visit_day_1": [10.0, 20.0]})
    ids = [f"a#{d}" for d in "xyz"] + ["a#r", "b#x", "b#y", "b#z"]
    probs = pd.DataFrame({"customer_id": ["a"] * 4 + ["b"] * 3, "candidate_id": ids, "disease": list("xyzr") + list("xyz"),
                          "prob": [0.9, 0.9, 0.9, 0.1, 0.9, 0.9, 0.9]})
    pred = NextVisitPrediction(np.array(["a", "b"]), np.full((2, 731), 0.01), probs)
    spells = pd.DataFrame({"spell_id": ["a#t", "b#t"], "customer_id": ["a", "b"], "split": "test"})
    cand = pd.DataFrame({"spell_id": ["a#t"] * 4 + ["b#t"] * 3, "candidate_id": ids, "candidate_kind": "series_in_progress",
                         "reference_dose_id": ["p#2"] * 3 + ["q#1", "p2#2", "p2#2", "p2#2"], "regimen_id": [1, 1, 1, 2, 1, 1, 1], "product_id": 10})
    true = pd.DataFrame({"customer_id": ["a", "a", "b"], "regimen_id": [1, 2, 1], "dose_no": [2, 1, 2],
                         "diseases": [("x", "y", "z"), ("r",), ("x", "y")]})  # b got only two of the three diseases of the dose
    out = ev.evaluate_dose_set_metrics(pred, truth, {"all": 0.5}, cand, spells, true).iloc[0]
    # a: predicted {xyz} hit, true {xyz} and {r}: tp 1, fn 1 (weight 1); b: predicted {xyz} not equal to {xy}: fp 1, fn 1 (weight 3)
    assert out.precision == pytest.approx(1 / 4) and out.recall == pytest.approx(1 / 5) and out.n_true_doses == 3 and out.n_predicted_doses == 2
    assert out.exact_set_match == 0.0


def test_a_part_reads_only_the_rows_of_its_customers_and_the_candidate_parts_in_order(synthetic, tmp_path, monkeypatch):
    from schedpred import config, preprocess_inputs as pi
    from schedpred import evaluation as ev

    p3 = pi.build_all(synthetic, config.FORECAST_ORIGIN, config.TRAIN_START, config.DATA_END)
    folder = tmp_path / "processed"
    folder.mkdir()
    for name in ev.PART2_TABLES:
        synthetic[name].to_parquet(folder / f"{name}.parquet", index=False)
    for name in ("vaccine_disease", "visits", "spells"):
        p3[name].to_parquet(folder / f"{name}.parquet", index=False)
    half = len(p3["candidates"]) // 2  # the candidates in two part files, as for the full population
    p3["candidates"].iloc[:half].to_parquet(folder / "candidates_part_000.parquet", index=False)
    p3["candidates"].iloc[half:].to_parquet(folder / "candidates_part_001.parquet", index=False)
    monkeypatch.setattr(config, "SYNTHETIC_DIR", tmp_path)
    whole, _ = ev.load_tables("synthetic")
    p3["candidates"].to_parquet(tmp_path / "one_file.parquet", index=False)
    pd.testing.assert_frame_equal(whole["candidates"], pd.read_parquet(tmp_path / "one_file.parquet"))  # the parts read as one file
    ids = sorted(whole["spells"].customer_id.unique())[:25]
    part, _ = ev.load_tables("synthetic", customer_ids=ids, weekly_doses=False)
    assert "weekly_doses" not in part
    pd.testing.assert_frame_equal(ev.load_tables("synthetic", customer_ids=ids)[0]["weekly_doses"], whole["weekly_doses"])
    for name in ("customer", "dose_history", "visits", "spells"):
        want = whole[name][whole[name].customer_id.isin(ids)].reset_index(drop=True)
        pd.testing.assert_frame_equal(part[name].reset_index(drop=True), want, check_dtype=True)
    want = whole["candidates"][whole["candidates"].spell_id.isin(part["spells"].spell_id)].reset_index(drop=True)
    pd.testing.assert_frame_equal(part["candidates"], want)
    pd.testing.assert_frame_equal(part["regimen"], whole["regimen"])
