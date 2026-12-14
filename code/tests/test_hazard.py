"""Tests of the two-part hazard model (hazard.py). Stub tables stand in for the shared inputs of part 3."""

import json

import numpy as np
import pandas as pd
import pytest

from schedpred import config, due_dates
from schedpred import hazard as hz
from schedpred import hazard_inputs as ph
from schedpred.evaluation import NextVisitPrediction
from test_hazard_inputs import make_stub

T = pd.Timestamp
CUT = T("2025-10-31")  # the forecast origin used as the cut-off in the tests


@pytest.fixture(scope="module")
def fitted():
    stub = make_stub(500, seed=1)
    model, report, validation = hz.fit_hazard_model(
        stub["spells"], stub["customer"], stub["visits"], stub["candidates"], cutoff=CUT, no_visit_block_days=7, seed=1)
    return stub, model, report, validation


def frames(stub, n=20, due=30):
    """Prediction inputs for the first n stub customers, all with a booked dose due on the given day."""
    spells = stub["spells"].iloc[:n]
    feat = ph.spell_features(spells, stub["visits"], stub["customer"])
    cand = stub["candidates"][stub["candidates"]["spell_id"].isin(spells["spell_id"])].copy()
    cand["days_until_due_date"] = np.where(cand["candidate_id"] == "A", due, 400)
    return feat, cand


def test_fit_report_counts_and_no_row_after_cutoff(fitted):
    stub, model, report, _ = fitted
    assert report.n_rows_kept < 0.4 * report.n_rows_full
    assert report.n_columns == len(model.date_pre.column_names) == len(model.date_part.coefficients)
    assert report.customers_used_share == 1.0


def test_hazards_shape_range_and_last_bin_is_one(fitted):
    stub, model, *_ = fitted
    feat, cand = frames(stub)
    h = model.hazards_for(feat, cand)
    assert h.shape == (20, 731) and (h >= 0).all() and (h <= 1).all() and not np.isnan(h).any()
    assert (h[:, 730] == 1.0).all()  # the last bin takes everything that has not happened by day 730


def test_day_probabilities_of_each_customer_sum_to_one(fitted):
    stub, model, *_ = fitted
    feat, cand = frames(stub)
    h = model.hazards_for(feat, cand).astype(np.float64)
    survival_before = np.concatenate([np.ones((len(h), 1)), np.cumprod(1 - h, axis=1)[:, :-1]], axis=1)
    np.testing.assert_allclose((h * survival_before).sum(axis=1), 1.0, atol=1e-9)


def test_hazard_peaks_near_the_due_day(fitted):
    stub, model, *_ = fitted
    feat, cand = frames(stub, due=40)
    mean_h = model.hazards_for(feat, cand)[:, :200].mean(axis=0)
    assert 25 <= int(mean_h.argmax()) + 1 <= 60  # in the stub the visits happen around the due day


def test_median_day_examples_and_later_flag():
    const = np.full((3, 731), 0.01)
    day, later = hz.HazardModel.median_days(const, np.array([0, 40, 0]))
    assert day[0] == 69 and not later[0]
    assert day[1] == 40 + 69 and not later[1]  # constant hazard has no memory
    low = np.full((1, 731), 0.0001)
    low[:, 730] = 1.0
    day, later = hz.HazardModel.median_days(low, np.array([0]))
    assert day[0] == 731 and later[0]  # S(730) > 0.5: the median is in the "later" bin, flagged
    day, later = hz.HazardModel.median_days(const, np.array([800]))
    assert day[0] == 731 and later[0]


def test_dose_probabilities_one_row_per_disease_and_sensible_order(fitted):
    stub, model, *_ = fitted
    feat, cand = frames(stub, due=30)
    probs = model.dose_probabilities(feat, cand, np.full(len(feat), 30))
    assert set(probs.columns) == {"customer_id", "candidate_id", "disease", "prob"}
    a = probs[probs["candidate_id"] == "A"]
    b = probs[probs["candidate_id"] == "B"]
    assert len(a) == 2 * len(feat) and len(b) == len(feat)  # dose A covers two diseases
    assert a["prob"].mean() > b["prob"].mean()  # the dose due now is far more likely than the one due on day 400
    assert probs["prob"].between(0, 1).all()


def test_predict_frames_returns_next_visit_prediction_with_median_day(fitted):
    stub, model, *_ = fitted
    feat, cand = frames(stub)
    prediction, info = model.predict_frames(feat, cand, np.zeros(len(feat), dtype=int))
    assert isinstance(prediction, NextVisitPrediction) and prediction.n_customers == 20
    assert info["visit_day"].between(1, 731).all() and not info["median_is_later"].any()
    sampled, _ = model.predict_frames(feat, cand, np.zeros(len(feat), dtype=int), visit_days=np.full(len(feat), 10))
    assert (_["visit_day"] == 10).all() and len(sampled.dose_probs) == len(prediction.dose_probs)


def test_predict_next_from_customer_states(fitted):
    stub, model, *_ = fitted
    row = stub["spells"].iloc[0]
    cid = row["customer_id"]
    visits = stub["visits"][stub["visits"]["customer_id"] == cid].copy()
    visits["vaccine_ids"] = [[1]] * len(visits)
    visits["diseases"] = [["d1"]] * len(visits)
    cust = stub["customer"].set_index("customer_id").loc[cid]
    cand = stub["candidates"][stub["candidates"]["spell_id"] == row["spell_id"]].drop(columns=["spell_id", "is_given_at_next_visit"]).copy()
    state = due_dates.CustomerState(
        customer_id=cid, step_date=config.FORECAST_ORIGIN, birth_date=cust["birth_date"],
        static={"sex": cust["sex"], "first_visit_date": cust["first_visit_date"], "sample_weight": 2.0},
        visits=visits, last_provider_visit=row["start_date"], days_waited=20, candidates=cand)
    prediction = model.predict_next([state, state.__class__(**{**state.__dict__, "customer_id": "other"})])
    assert isinstance(prediction, NextVisitPrediction) and prediction.hazards.shape == (2, 731)
    one = model.predict_next(state)
    np.testing.assert_allclose(one.hazards[0], prediction.hazards[0], atol=1e-9)


def test_candidate_without_due_date_gives_a_prediction_without_nan(fitted):
    stub, model, *_ = fitted
    feat, cand = frames(stub, n=3)
    cand["days_until_due_date"] = np.nan
    cand["is_interval_missing"] = True
    pred, _info = model.predict_frames(feat, cand, np.zeros(3, dtype=int))
    assert not np.isnan(pred.hazards).any() and not pred.dose_probs["prob"].isna().any()


def test_save_and_load_give_the_same_hazards(fitted, tmp_path):
    stub, model, *_ = fitted
    feat, cand = frames(stub, n=5)
    model.save(tmp_path / "m")
    again = hz.HazardModel.load(tmp_path / "m")
    np.testing.assert_allclose(again.hazards_for(feat, cand), model.hazards_for(feat, cand), atol=1e-7)


def test_write_predictions_columns(fitted, tmp_path):
    stub, model, *_ = fitted
    feat, cand = frames(stub, n=4)
    waited = np.array([0, 5, 10, 15])
    pred, _ = model.predict_frames(feat, cand, waited)
    visit_path, dose_path = hz.write_predictions(pred, tmp_path, config.FORECAST_ORIGIN, 1, waited, {"all": 0.5})
    v = pd.read_parquet(visit_path)
    d = pd.read_parquet(dose_path)
    assert list(v.columns[:5]) == ["model", "customer_id", "origin", "chain_step", "days_waited_at_origin"]
    assert v.columns[5] == "hazard_001" and v.columns[-1] == "hazard_731" and len(v) == 4
    assert list(d.columns) == ["model", "customer_id", "origin", "chain_step", "candidate_id", "disease", "prob", "predicted"]
    assert set(d["predicted"].unique()) <= {0, 1}


def test_fit_never_reads_test_spells(fitted):
    stub, _model, *_ = fitted
    spells = stub["spells"].copy()
    test = spells.iloc[:5].copy()
    test["split"] = "test"
    test["spell_id"] = test["spell_id"].str.replace("train", "test")
    mixed = pd.concat([spells, test], ignore_index=True)
    cand_test = stub["candidates"][stub["candidates"]["spell_id"].isin(spells["spell_id"].iloc[:5])].copy()
    cand_test["spell_id"] = cand_test["spell_id"].str.replace("train", "test")
    cand_test["is_given_at_next_visit"] = 1
    candidates = pd.concat([stub["candidates"], cand_test], ignore_index=True)
    _m, rep_mixed, _ = hz.fit_hazard_model(mixed, stub["customer"], stub["visits"], candidates, cutoff=CUT, no_visit_block_days=7, seed=1)
    _m2, rep_plain, _ = hz.fit_hazard_model(spells, stub["customer"], stub["visits"], stub["candidates"], cutoff=CUT, no_visit_block_days=7, seed=1)
    assert rep_mixed.n_rows_kept == rep_plain.n_rows_kept and rep_mixed.n_dose_rows == rep_plain.n_dose_rows


def test_peak_memory_converts_kilobytes_on_linux_and_keeps_bytes_on_macos(monkeypatch):
    import resource
    import sys
    monkeypatch.setattr(resource, "getrusage", lambda _who: type("U", (), {"ru_maxrss": 2_097_152})())
    monkeypatch.setattr(sys, "platform", "linux")
    assert hz.peak_memory_bytes() == 2_147_483_648
    monkeypatch.setattr(sys, "platform", "darwin")
    assert hz.peak_memory_bytes() == 2_097_152


def test_stage_timer_writes_one_line_per_stage_and_the_csv(tmp_path):
    lines: list = []
    with hz.StageTimer(lines, "mac", "demo stage", rows=10, columns=3):
        pass
    assert len(lines) == 1 and lines[0]["stage"] == "demo stage" and lines[0]["rows"] == 10
    assert lines[0]["peak_memory_bytes_after"] >= lines[0]["peak_memory_bytes_before"] > 0
    hz.write_stage_resources(lines, tmp_path / "stage_resources.csv")
    assert pd.read_csv(tmp_path / "stage_resources.csv").loc[0, "machine"] == "mac"


def test_fit_uses_every_customer_and_has_no_customer_share_argument(fitted):
    import inspect
    stub, _model, report, _val = fitted
    assert "customer_share" not in inspect.signature(hz.fit_hazard_model).parameters
    assert report.customers_used_share == 1.0
    assert report.n_dose_rows == report.n_dose_rows_full  # no dose row is dropped


def test_out_of_memory_stops_the_fit_with_a_message_that_names_the_stage(fitted, monkeypatch):
    stub = fitted[0]

    def boom(*_args, **_kwargs):
        raise MemoryError()
    monkeypatch.setattr(ph, "build_person_days", boom)
    with pytest.raises(MemoryError, match="person-day rows"):
        hz.fit_hazard_model(stub["spells"], stub["customer"], stub["visits"], stub["candidates"], cutoff=CUT, no_visit_block_days=7, seed=1)


def test_dose_part_has_no_class_weights_and_pr_auc_is_computed():
    assert hz.DosePartModel().class_weight is None
    label = np.r_[np.ones(3), np.zeros(97)].astype(int)
    assert hz.dose_pr_auc(label, np.r_[np.full(3, 0.9), np.full(97, 0.1)]) == pytest.approx(1.0)
    assert hz.dose_pr_auc(np.zeros(5, dtype=int), np.full(5, 0.5)) != hz.dose_pr_auc(np.zeros(5, dtype=int), np.full(5, 0.5))  # NaN


def test_a_run_of_the_dose_part_is_unweighted_by_class(fitted):
    """The mean predicted chance of the held-out rows is close to the observed share, which class weights would break."""
    _stub, _model, _report, validation = fitted
    assert validation["prob"].mean() == pytest.approx(validation["is_given_at_next_visit"].astype(float).mean(), abs=0.05)


# ---- dose-history features: the same values from doses_at (training) and CustomerState.doses (prediction) ----
def test_dose_history_features_agree_between_doses_at_and_states_at():
    from schedpred import config as cfg, preprocess_inputs as pi
    folder = cfg.SYNTHETIC_DIR / "processed"
    if not (folder / "dose_history.parquet").exists():
        pytest.skip("synthetic cleaned tables not generated")
    tables = {n: pd.read_parquet(folder / f"{n}.parquet") for n in ("customer", "dose_history", "regimen")}
    spells = pd.read_parquet(folder / "spells.parquet", columns=["customer_id", "spell_id", "start_date", "split"])
    spells = spells[(spells["split"] == "test")].head(150)
    anchors = pd.DataFrame({"anchor_id": spells["spell_id"], "customer_id": spells["customer_id"], "step_date": pd.to_datetime(spells["start_date"])})
    anchors = anchors[anchors["step_date"] <= cfg.FORECAST_ORIGIN]
    doses = pi.doses_at(tables, anchors, cfg.FORECAST_ORIGIN, cfg.TEST_END)
    training_side = ph.dose_history_features(doses, anchors.set_index("anchor_id")["step_date"], key="anchor_id", all_keys=anchors["anchor_id"]).set_index("anchor_id")
    states = pi.states_at(tables, pd.DataFrame({"customer_id": anchors["customer_id"], "step_date": anchors["step_date"]}), cfg.FORECAST_ORIGIN, cfg.TEST_END)
    for state, anchor in zip(states, anchors["anchor_id"]):
        frame = state.doses.copy()
        frame["customer_id"] = state.customer_id
        theirs = ph.dose_history_features(frame, state.last_provider_visit, all_keys=[state.customer_id]).iloc[0]
        mine = training_side.loc[anchor]
        for column in ph.DOSE_HISTORY_COLUMNS:
            assert theirs[column] == pytest.approx(mine[column]), (anchor, column)


def test_fit_with_dose_feature_table_changes_the_columns_not_the_flow(fitted):
    stub, *_ = fitted
    ids = stub["spells"]["spell_id"]
    dose_feat = pd.DataFrame({"spell_id": ids, "past_switch_count": 1.0, "mean_past_delay_days": 3.0, "is_past_delay_missing": 0.0})
    model, report, _ = hz.fit_hazard_model(stub["spells"], stub["customer"], stub["visits"], stub["candidates"], cutoff=CUT, no_visit_block_days=7, seed=1, dose_feat=dose_feat)
    assert "mean_past_delay_days" in model.date_pre.numeric and report.n_columns == len(model.date_part.coefficients)


# ---- thresholds: the shared rule (evaluation.select_dose_thresholds), 50 given doses from 20 customers -------------------
def _validation(n_pairs, n_customers):
    """Held-out rows: a big group "big" that always qualifies and a group "g" with n_pairs given (customer, disease) pairs
    from n_customers customers (every customer has one candidate dose, with one disease, and one more with no given dose)."""
    rows = []
    rng = np.random.default_rng(3)

    def add(customer, group, diseases, given, prob):
        rows.append({"spell_id": f"{customer}#1", "customer_id": customer, "candidate_id": f"{customer}-A", "diseases": tuple(diseases),
                     "is_given_at_next_visit": int(given), "prob": prob, "age_group": group, "sample_weight": 1.0})

    for i in range(100):
        add(f"b{i}", "big", ["d1", "d2"], True, 0.9 if i % 5 else 0.3)
    per_customer = [n_pairs // n_customers + (1 if i < n_pairs % n_customers else 0) for i in range(n_customers)]
    for i, k in enumerate(per_customer):
        add(f"c{i}", "g", [f"x{j}" for j in range(k)], True, 0.6)
    for i in range(30):
        add(f"n{i}", "g", ["y"], False, float(rng.random() * 0.4))
    return pd.DataFrame(rows)


def test_group_threshold_boundaries_50_given_doses_and_20_customers():
    for n_pairs, n_cust, own in [(49, 20, False), (50, 20, True), (60, 19, False), (60, 20, True)]:
        thr, table, _ = hz.tune_thresholds(_validation(n_pairs, n_cust))
        assert ("g" in thr) is own, (n_pairs, n_cust)
        row = table.set_index("age_bin").loc["g"]
        assert bool(row["uses_common_threshold"]) is (not own) and row["n_positive_doses"] == n_pairs
        assert "all" in thr and "big" in thr


def test_threshold_sensitivity_has_two_rows_and_equal_scores_when_all_are_common():
    thr, table, (held, probs) = hz.tune_thresholds(_validation(49, 20))
    sens = hz.threshold_sensitivity(held, probs, thr)
    assert len(sens) == 2 and set(sens.columns) == {"rule", "micro_precision", "micro_recall", "micro_f1"}
    only_common = hz.threshold_sensitivity(held, probs, {"all": thr["all"]})
    assert only_common["micro_f1"].iloc[0] == pytest.approx(only_common["micro_f1"].iloc[1])


def test_held_out_frames_accepts_arrow_list_columns():
    import pyarrow as pa
    v = _validation(60, 20)
    v["diseases"] = pd.Series([list(t) for t in v["diseases"]], dtype=pd.ArrowDtype(pa.list_(pa.string())))
    v["is_given_at_next_visit"] = v["is_given_at_next_visit"].astype("Int8")
    held, probs = hz.held_out_frames(v)
    assert held["diseases_1"].map(len).sum() == 100 * 2 + 60 and len(held) == 100 + 20 + 30
    assert {"customer_id", "candidate_id", "disease", "prob"} <= set(probs.columns)
    thr, table, _ = hz.tune_thresholds(v)
    assert "g" in thr and table.set_index("age_bin").loc["g", "n_positive_doses"] == 60


def test_three_step_chain_runs_with_the_hazard_model_on_synthetic_data():
    """predict_next works with the chaining driver (evaluation_chain.chain_states) for three steps."""
    import pyarrow.parquet as pq
    from schedpred import config as cfg, evaluation_chain as ec, preprocess_inputs as pi
    folder = cfg.SYNTHETIC_DIR / "processed"
    if not (folder / "dose_history.parquet").exists():
        pytest.skip("synthetic cleaned tables not generated")
    tables = {n: pd.read_parquet(folder / f"{n}.parquet") for n in ("customer", "dose_history", "regimen")}
    spells = pd.read_parquet(folder / "spells.parquet")
    visits = pq.read_table(folder / "visits.parquet", columns=["customer_id", "visit_date", "source", "n_doses", "days_since_previous_visit"]).to_pandas(ignore_metadata=True)
    candidates = pd.read_parquet(folder / "candidates.parquet")
    model, _report, _val = hz.fit_hazard_model(spells, tables["customer"], visits, candidates, cutoff=CUT, no_visit_block_days=7, seed=0)
    states = pi.build_states(tables, cfg.FORECAST_ORIGIN, cfg.TRAIN_START, cfg.TEST_END, customer_ids=spells[spells["split"] == "test"]["customer_id"].head(40))
    assert states
    table, counts = ec.chain_states(states, model.predict_next, tables["regimen"], max_steps=3, mode="median")
    assert list(table.columns) == list(ec.CHAIN_COLUMNS) and counts["n_customers"] == len(states)
    assert table["chain_step"].between(1, 3).all()
    sampled, _ = ec.chain_states(states, model.predict_next, tables["regimen"], max_steps=3, mode="sample", rng=np.random.default_rng(1))
    assert sampled["chain_step"].max() <= 3


def test_cutoff_is_required_and_the_held_out_split_uses_the_shared_seed(fitted):
    stub, *_ = fitted
    with pytest.raises(TypeError):
        hz.fit_hazard_model(stub["spells"], stub["customer"], stub["visits"], stub["candidates"])
    ids = pd.Index(stub["customer"]["customer_id"])
    np.testing.assert_array_equal(ph.hazard_is_validation_customer(ids), ph.hazard_is_validation_customer(ids, seed=ph.HAZARD_VALIDATION_CUSTOMER_SEED))
    # the held-out customers do not depend on the seed of the run
    a = hz.fit_hazard_model(stub["spells"], stub["customer"], stub["visits"], stub["candidates"], cutoff=CUT, no_visit_block_days=7, seed=1)[2]
    b = hz.fit_hazard_model(stub["spells"], stub["customer"], stub["visits"], stub["candidates"], cutoff=CUT, no_visit_block_days=7, seed=2)[2]
    assert set(a["customer_id"]) == set(b["customer_id"])


# ---- anonymous inputs of the date part and the two stages inputs and fit ----------------------
def _load_script():
    import importlib.util
    path = config.PROJECT_ROOT / "scripts" / "hazard_train.py"
    spec = importlib.util.spec_from_file_location("hazard_train_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_candidate_files_reads_every_part_file_as_one_table(tmp_path):
    """Three part files give three paths in name order, and the loader reads them as one table with every row."""
    import pyarrow.parquet as pq
    script = _load_script()
    frames = [pd.DataFrame({"spell_id": [f"s{k}{i}" for i in range(4)], "dose_no": np.arange(4) + k}) for k in range(3)]
    for k, frame in enumerate(frames):
        frame.to_parquet(tmp_path / f"candidates_part_{k:03d}.parquet", index=False)
    files = script.candidate_files(tmp_path)
    assert [f.name for f in files] == ["candidates_part_000.parquet", "candidates_part_001.parquet", "candidates_part_002.parquet"]
    table = pq.read_table([str(f) for f in files], filters=[("spell_id", "in", ["s00", "s23"])]).to_pandas()
    assert sorted(table["spell_id"]) == ["s00", "s23"]
    assert len(pq.read_table([str(f) for f in files]).to_pandas()) == 12


def test_candidate_files_stops_when_both_forms_are_present(tmp_path):
    """A folder with candidates.parquet and part files stops the run, so no customer is read twice."""
    script = _load_script()
    pd.DataFrame({"spell_id": ["a"]}).to_parquet(tmp_path / "candidates.parquet", index=False)
    pd.DataFrame({"spell_id": ["a"]}).to_parquet(tmp_path / "candidates_part_000.parquet", index=False)
    with pytest.raises(ValueError, match="keep one form"):
        script.candidate_files(tmp_path)


def test_candidate_files_stops_when_no_candidate_file_exists(tmp_path):
    """A folder without any candidate file stops the run with the folder name."""
    script = _load_script()
    with pytest.raises(FileNotFoundError, match="no candidates.parquet"):
        script.candidate_files(tmp_path)


def test_anonymous_inputs_round_trip_hold_no_id_and_fit_the_same_model(fitted, tmp_path):
    stub = make_stub(300, seed=2)
    inputs = hz.prepare_date_part(stub["spells"], stub["customer"], stub["visits"], stub["candidates"], CUT, no_visit_block_days=7, seed=1)
    manifest = ph.write_anonymous_date_inputs(tmp_path / "in", inputs.matrix, inputs.label, inputs.training_weight, inputs.date_pre,
                                              {"no_visit_block_days": 7, "seed": 1}, shuffle_seed=9)
    assert manifest["rows"] == len(inputs.matrix) and manifest["columns"] == inputs.matrix.shape[1]
    text = "".join(p.read_text() for p in (tmp_path / "in").glob("*.json"))
    assert "customer_id" not in text and "c0001" not in text and "#2024" not in text  # no id and no spell id in the files
    matrix, label, weight, pre, again = ph.read_anonymous_date_inputs(tmp_path / "in")
    assert len(matrix) == len(label) == len(weight) and matrix.dtype == np.float32 and pre.column_names == inputs.date_pre.column_names
    # the rows are in another order, but they are the same rows: the two fits give the same chances
    direct = hz.fit_date_part(inputs.matrix, inputs.label, inputs.training_weight, max_iter=1000)
    from_files = hz.fit_date_part(matrix, label, weight, max_iter=1000)
    # weakly determined coefficients may differ a little when the row order changes, so the check is on the chances the models give
    np.testing.assert_allclose(direct.probabilities(inputs.matrix), from_files.probabilities(inputs.matrix), atol=0.03)
    assert float(weight.sum()) == pytest.approx(float(inputs.training_weight.sum()), rel=1e-4) and int(label.sum()) == int(inputs.label.sum())


def test_the_files_of_the_anonymous_inputs_must_have_the_same_number_of_rows(tmp_path):
    stub = make_stub(100, seed=3)
    inputs = hz.prepare_date_part(stub["spells"], stub["customer"], stub["visits"], stub["candidates"], CUT, no_visit_block_days=7)
    ph.write_anonymous_date_inputs(tmp_path, inputs.matrix, inputs.label, inputs.training_weight, inputs.date_pre, {})
    np.save(tmp_path / "date_label.npy", np.zeros(3, dtype=np.int8))
    with pytest.raises(ValueError, match="same number of rows"):
        ph.read_anonymous_date_inputs(tmp_path)


def test_stage_inputs_then_stage_fit_write_their_files_and_never_overwrite(tmp_path, monkeypatch):
    import argparse
    script = _load_script()
    monkeypatch.setattr(script, "RESULTS_DIR", tmp_path)
    stub = make_stub(300, seed=4)
    args = argparse.Namespace(stage="inputs", source="synthetic", pilot=True, part3_folder=None, no_visit_block_days=1,
                              seed=1, C=1.0, max_iter=200, input_folder=None)
    lines: list = []
    script.run_inputs_stage(args, 0.0, stub["spells"], stub["customer"], stub["visits"], stub["candidates"], CUT, None, tmp_path, 0, lines)
    folder = next(tmp_path.glob("*_hazard_pilot_inputs"))
    for name in ("date_matrix.npy", "date_label.npy", "date_training_weight.npy", "date_preprocessor.json", "manifest.json", "settings.json",
                 "weekday_check.csv", "stage_resources.csv", "handover.json"):
        assert (folder / name).exists(), name
    args.stage, args.input_folder = "fit", str(folder)
    script.run_fit_stage(args, 0.0)
    fit_folder = next(tmp_path.glob("*_hazard_pilot_fit"))
    coefficients = pd.read_csv(fit_folder / "coefficients_date_part.csv")
    assert len(coefficients) == len(pd.read_json(folder / "manifest.json", typ="series")["column_names"])
    stages = pd.read_csv(fit_folder / "stage_resources.csv")
    assert set(stages["machine"]) == {"cluster"} and "date part: fit" in stages["stage"].tolist()
    script.run_fit_stage(args, 0.0)  # a second run gets its own folder
    assert len(list(tmp_path.glob("*_hazard_pilot_fit*"))) == 2


def test_the_script_stops_and_asks_when_a_weekday_is_more_than_one_percent_off(tmp_path):
    script = _load_script()
    ok = pd.DataFrame({"weekday": ph.WEEKDAY_NAMES, "difference_share": 0.001, "outside_tolerance": False})
    script.stop_if_weekdays_differ(ok, tmp_path / "ok")
    assert (tmp_path / "ok" / "weekday_check.csv").exists()
    bad = ok.copy()
    bad.loc[6, ["difference_share", "outside_tolerance"]] = [0.02, True]
    with pytest.raises(SystemExit, match="Sunday"):
        script.stop_if_weekdays_differ(bad, tmp_path / "bad")
    assert (tmp_path / "bad" / "weekday_check.csv").exists()  # the check is kept so it can be read after the stop


def test_the_handover_scan_finds_an_identifier_and_accepts_a_clean_folder(tmp_path):
    stub = make_stub(100, seed=5)
    inputs = hz.prepare_date_part(stub["spells"], stub["customer"], stub["visits"], stub["candidates"], CUT, no_visit_block_days=7, seed=1)
    ph.write_anonymous_date_inputs(tmp_path, inputs.matrix, inputs.label, inputs.training_weight, inputs.date_pre, {"no_visit_block_days": 7})
    ids = stub["spells"]["customer_id"]
    clean = ph.scan_anonymous_folder(tmp_path, ids)
    assert clean["ok"] and clean["numeric_only"] and clean["size_bytes"] > 0 and {"manifest.json", "date_matrix.npy"} <= {f["name"] for f in clean["files"]}
    (tmp_path / "notes.json").write_text('{"customer": "' + ids.iloc[0] + '"}')
    (tmp_path / "bad.json").write_text('{"customer_id": 1}')
    np.save(tmp_path / "names.npy", np.array(["a", "b"]))
    found = ph.scan_anonymous_folder(tmp_path, ids)
    assert not found["ok"] and not found["numeric_only"]
    assert any("identifier" in x for x in found["problems"]) and any("customer_id" in x for x in found["problems"])


def test_date_part_inputs_with_the_shared_open_state_equal_those_from_the_candidates():
    """The open planned-dose state given as an argument and the one taken from the candidates table give the same matrix."""
    stub = make_stub(300, seed=2)
    cand = stub["candidates"]
    open_rows = cand[cand["has_open_planned_dose"].astype(int) == 1]
    age = open_rows.groupby("spell_id")["open_planned_dose_age_days"].min()
    state = pd.DataFrame({"spell_id": stub["spells"]["spell_id"].to_numpy()})
    state["has_open_planned_dose"] = state["spell_id"].isin(age.index)
    state["newest_open_planned_dose_age_days"] = pd.array(state["spell_id"].map(age), dtype="Int64")
    a = hz.prepare_date_part(stub["spells"], stub["customer"], stub["visits"], cand, CUT, no_visit_block_days=7, seed=1)
    b = hz.prepare_date_part(stub["spells"], stub["customer"], stub["visits"], cand, CUT, no_visit_block_days=7, seed=1, open_state=state)
    np.testing.assert_array_equal(a.matrix, b.matrix)


def test_open_planned_dose_state_in_a_chain_equals_the_shared_function_at_the_origin_and_after_a_predicted_visit():
    """In the chain the two date-part columns come from the candidate columns of the state.

    At the origin and after one predicted visit (20 days later, giving the first disease with an open planned-dose row) the values read from the
    candidates of the state (the DueIndex fallback) equal ``preprocess_inputs.open_planned_doses_at`` on dose rows where the predicted dose is
    marked as given on the predicted date. The real rows after the origin are never used: rows created after the origin are dropped and
    doses completed after the origin are made open again, so no future information enters the comparison.
    """
    from schedpred import config as cfg, due_dates as dd, preprocess_inputs as pi
    folder = cfg.SYNTHETIC_DIR / "processed"
    if not (folder / "dose_history.parquet").exists():
        pytest.skip("synthetic cleaned tables not generated")
    tables = {n: pd.read_parquet(folder / f"{n}.parquet") for n in ("customer", "dose_history", "regimen")}
    spells = pd.read_parquet(folder / "spells.parquet")
    ids = spells[spells["split"] == "test"]["customer_id"].head(300)
    states = pi.build_states(tables, cfg.FORECAST_ORIGIN, cfg.TRAIN_START, cfg.TEST_END, customer_ids=ids)
    origin = pd.Timestamp(cfg.FORECAST_ORIGIN)
    dh = tables["dose_history"]
    dh = dh[dh["schedule_created_at"] <= origin + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)].copy()  # nothing created after the origin
    dh.loc[dh["completed_on"] > origin, "completed_on"] = pd.NaT  # a dose given after the origin is still open at the origin
    reg_diseases = tables["regimen"].drop_duplicates("regimen_id").set_index("regimen_id")["disease_list"]

    def from_state(state):
        cand = state.candidates.assign(spell_id=state.customer_id)
        index = ph.DueIndex(pd.Index([state.customer_id]), cand)
        return int(index.customer_has_open_planned_dose[0]), float(index.open_planned_dose_age_at_start[0])

    def from_shared(rows, customer_id, day):
        out = pi.open_planned_doses_at(rows, [customer_id], day).iloc[0]
        return int(out["has_open_planned_dose"]), (0.0 if pd.isna(out["newest_open_planned_dose_age_days"]) else float(out["newest_open_planned_dose_age_days"]))

    n_origin = n_step = differences = 0
    for state in states:
        rows = dh[dh["customer_id"] == state.customer_id]
        n_origin += 1
        differences += from_state(state) != from_shared(rows, state.customer_id, state.step_date)
        open_candidates = state.candidates[state.candidates["has_open_planned_dose"] == 1]
        if open_candidates.empty:
            continue
        visit_date = state.step_date + pd.Timedelta(days=20)
        given = open_candidates.iloc[[0]]
        after = dd.update_candidates(state, visit_date, list(given["candidate_id"]), tables["regimen"])
        # the same visit in the dose rows: the open rows of the regimens of the given diseases are given on the predicted date
        given_diseases = set(dd.split_diseases(reg_diseases.get(int(given["regimen_id"].iloc[0]))))
        marked = rows.copy()
        is_open = marked["source"].eq("internal") & marked["completed_on"].isna()
        of_given = marked["regimen_id"].map(lambda r: bool(given_diseases & set(dd.split_diseases(reg_diseases.get(int(r)))))) if len(marked) else pd.Series(dtype=bool)
        marked.loc[is_open & of_given, "completed_on"] = visit_date
        n_step += 1
        differences += from_state(after) != from_shared(marked, state.customer_id, visit_date)
    assert n_origin > 0 and n_step > 0
    assert differences == 0, f"{differences} differences in {n_origin} states at the origin and {n_step} states after one predicted visit"


def test_dose_probability_at_the_predicted_day_differs_from_day_zero_for_a_due_dose(fitted):
    """``predict_next(states, visit_days=...)`` and ``predict_frames(..., visit_days=...)`` compute the dose
    probabilities AT the given day (days since the last provider visit), not at the start of the step.
    A dose due on day 30 is far more likely at day 30 than at day 0."""
    stub, model, *_ = fitted
    feat, cand = frames(stub, due=30)
    at_start, _ = model.predict_frames(feat, cand, np.zeros(len(feat), dtype=int), visit_days=np.zeros(len(feat), dtype=int))
    at_due, _ = model.predict_frames(feat, cand, np.zeros(len(feat), dtype=int), visit_days=np.full(len(feat), 30))
    a0 = at_start.dose_probs[at_start.dose_probs["candidate_id"] == "A"]["prob"]
    a30 = at_due.dose_probs[at_due.dose_probs["candidate_id"] == "A"]["prob"]
    print("dose A mean probability: day 0", round(float(a0.mean()), 3), "| day 30 (due)", round(float(a30.mean()), 3))
    assert a30.mean() > a0.mean()


def _in_memory_loader(stub):
    """The group loader of the tests: slices of the stub tables (the script reads parquet files filtered on the group instead)."""
    def load(group_ids, group_spells):
        return {"visits": stub["visits"][stub["visits"]["customer_id"].isin(group_ids)],
                "candidates": stub["candidates"][stub["candidates"]["spell_id"].isin(group_spells["spell_id"])],
                "dose_feat": None, "open_state": None}
    return load


def test_build_by_groups_equals_the_one_pass_build():
    """Grouped build equals the one-pass build: rows, labels, weights and order equal (after sorting by spell and day), scaled matrix within 1e-5, mean and deviation within 1e-9."""
    stub = make_stub(600, seed=5)
    one = hz.prepare_date_part(stub["spells"], stub["customer"], stub["visits"], stub["candidates"], CUT, no_visit_block_days=7, seed=1)
    grouped = hz.prepare_date_part_in_groups(stub["spells"], stub["customer"], CUT, _in_memory_loader(stub), no_visit_block_days=7, seed=1,
                                             customers_per_group=100, keep_tables=True)
    assert grouped.n_groups > 1
    key_one = one.table[["spell_id", "day"]].reset_index(drop=True)
    key_grouped = grouped.table[["spell_id", "day"]].reset_index(drop=True)
    order_one = np.lexsort((key_one["day"], key_one["spell_id"]))
    order_grouped = np.lexsort((key_grouped["day"], key_grouped["spell_id"]))
    assert grouped.n_rows == len(one.table) and grouped.n_rows_full == one.n_rows_full and grouped.n_label1 == one.n_label1
    assert key_one.iloc[order_one].reset_index(drop=True).equals(key_grouped.iloc[order_grouped].reset_index(drop=True))
    np.testing.assert_array_equal(one.label[order_one], grouped.label[order_grouped])
    np.testing.assert_array_equal(one.training_weight[order_one], grouped.training_weight[order_grouped])
    assert np.abs(one.matrix[order_one] - grouped.matrix[order_grouped]).max() < 1e-5
    for name in one.date_pre.numeric:
        assert grouped.date_pre.means[name] == pytest.approx(one.date_pre.means[name], rel=1e-9, abs=1e-9)
        assert grouped.date_pre.stds[name] == pytest.approx(one.date_pre.stds[name], rel=1e-9, abs=1e-9)
    assert grouped.date_pre.column_names == one.date_pre.column_names
    pd.testing.assert_frame_equal(grouped.weekday_check, one.weekday_check, check_dtype=False)


def test_build_by_groups_written_to_a_folder_holds_the_same_rows_shuffled(tmp_path):
    stub = make_stub(300, seed=6)
    kept = hz.prepare_date_part_in_groups(stub["spells"], stub["customer"], CUT, _in_memory_loader(stub), seed=2, customers_per_group=80)
    out = hz.prepare_date_part_in_groups(stub["spells"], stub["customer"], CUT, _in_memory_loader(stub), seed=2, customers_per_group=80,
                                         folder=tmp_path / "in", settings={"origin": "2025-10-31"}, shuffle_seed=9)
    matrix, label, weight, pre, manifest = ph.read_anonymous_date_inputs(tmp_path / "in")
    assert not (tmp_path / "in" / "_date_matrix_by_groups.npy").exists() and manifest["n_groups"] == out.n_groups and manifest["rows"] == len(matrix)
    assert matrix.shape == kept.matrix.shape and label.sum() == kept.label.sum() and weight.sum() == pytest.approx(kept.training_weight.sum())
    assert not np.array_equal(matrix, kept.matrix)  # shuffled
    sort_a = np.lexsort(matrix.T[::-1]); sort_b = np.lexsort(kept.matrix.T[::-1])  # sort by every column
    np.testing.assert_array_equal(matrix[sort_a], kept.matrix[sort_b])  # the same rows
    assert ph.scan_anonymous_folder(tmp_path / "in")["ok"]


def test_dose_inputs_by_groups_equal_the_one_pass_dose_rows():
    stub = make_stub(600, seed=5)
    train = stub["spells"][stub["spells"]["split"] == "train"]
    ids = pd.Index(train["customer_id"].unique())
    held = ph.hazard_is_validation_customer(ids.to_numpy(), seed=ph.HAZARD_VALIDATION_CUSTOMER_SEED)
    kept = train[train["customer_id"].isin(ids[~held])]
    feat = ph.spell_features(kept, stub["visits"], stub["customer"])
    rows = ph.build_candidate_rows(kept, feat, stub["candidates"][stub["candidates"]["spell_id"].isin(feat["spell_id"])])
    pre = ph.dose_preprocessor().fit(rows, rows["sample_weight"].to_numpy())
    one = pre.transform(rows)
    grouped = hz.prepare_dose_part_in_groups(stub["spells"], stub["customer"], _in_memory_loader(stub), customers_per_group=100, keep_rows=True)
    assert grouped.n_groups > 1 and grouped.n_rows == len(rows) and grouped.date_pre.column_names == pre.column_names
    order_one = np.lexsort((rows["candidate_id"], rows["spell_id"]))
    order_grouped = np.lexsort((grouped.table["candidate_id"], grouped.table["spell_id"]))
    np.testing.assert_array_equal(rows["is_given_at_next_visit"].to_numpy().astype(np.int8)[order_one], grouped.label[order_grouped])
    assert np.abs(one[order_one] - grouped.matrix[order_grouped]).max() < 1e-5
    assert grouped.date_pre.diseases == pre.diseases


def test_inputs_fit_assemble_stages_on_the_synthetic_tables_give_a_model_that_predicts(tmp_path, monkeypatch):
    """Inputs with both parts (by groups), the fit on the anonymous files, the assembly with the thresholds on the Mac, and the saved model predicts."""
    import argparse
    from schedpred import config as cfg, preprocess_inputs as pi
    folder = cfg.SYNTHETIC_DIR / "processed"
    if not (folder / "dose_history.parquet").exists():
        pytest.skip("synthetic cleaned tables not generated")
    script = _load_script()
    monkeypatch.setattr(script, "RESULTS_DIR", tmp_path)
    base, part3 = script.locate_tables("synthetic", True)
    args = argparse.Namespace(stage="inputs", source="synthetic", pilot=True, part3_folder=None, no_visit_block_days=7, seed=1, C=1.0, max_iter=100,
                              input_folder=None, fit_folder=None, customers_per_group=300, model_folder=None, predict_block=400)
    origin = pd.Timestamp(cfg.FORECAST_ORIGIN)
    script.run_inputs_stage_by_groups(args, 0.0, base, part3, origin)
    inputs = next(tmp_path.glob("*_hazard_pilot_inputs"))
    for name in ("dose_matrix.npy", "dose_label.npy", "dose_weight.npy", "dose_preprocessor.json", "date_matrix.npy"):
        assert (inputs / name).exists(), name
    assert json.loads((inputs / "handover.json").read_text())["no_identifier_found"]
    args.stage, args.input_folder = "fit", str(inputs)
    script.run_fit_stage(args, 0.0)
    fit = next(tmp_path.glob("*_hazard_pilot_fit"))
    assert (fit / "dose_part.npz").exists() and (fit / "coefficients_dose_part.csv").exists()
    args.stage, args.fit_folder = "assemble", str(fit)
    script.run_assemble_stage(args, 0.0, base, part3, origin)
    model_folder = next(tmp_path.glob("*_hazard_pilot_model"))
    model = hz.HazardModel.load(model_folder)
    assert model.thresholds
    # the saved held-out dose rows are the ones the thresholds were tuned on: tuning again on the file gives the same thresholds
    heldout = pd.read_parquet(model_folder / "heldout_dose_probabilities.parquet")
    settings = json.loads((model_folder / "settings.json").read_text())
    assert list(heldout.columns) == list(settings["heldout_dose_probabilities"]["columns"])
    assert len(heldout) == settings["held_out_dose_rows"] and heldout["prob"].between(0, 1).all()
    assert set(heldout["is_given_at_next_visit"].astype(int)) <= {0, 1}
    assert hz.tune_thresholds(heldout)[0] == model.thresholds
    # the prediction stage on the Mac: next_visit.parquet, dose_probs.parquet and thresholds.json for every test customer and candidate
    args.stage, args.model_folder, args.predict_block = "predict", str(model_folder), 400
    script.run_predict_stage(args, 0.0, base, part3, origin)
    run = next(tmp_path.glob("*_hazard_pilot_predict"))
    test_spells = pd.read_parquet(part3 / "spells.parquet").query("split == 'test'")
    next_visit = pd.read_parquet(run / "predictions" / "next_visit.parquet")
    dose_probs = pd.read_parquet(run / "predictions" / "dose_probs.parquet")
    assert set(next_visit["customer_id"]) == set(test_spells["customer_id"]) and next_visit["customer_id"].is_unique
    assert [c for c in next_visit.columns if c.startswith("hazard_")][-1] == "hazard_731" and len(next_visit) == test_spells["customer_id"].nunique()
    test_candidates = pd.read_parquet(part3 / "candidates.parquet", columns=["spell_id", "disease"]).merge(test_spells[["spell_id", "customer_id"]], on="spell_id")
    assert len(dose_probs) == len(test_candidates.drop_duplicates(["customer_id", "disease"])) and set(dose_probs["customer_id"]) == set(test_spells["customer_id"])
    assert {"customer_id", "candidate_id", "disease", "prob", "predicted"} <= set(dose_probs.columns) and (run / "thresholds.json").exists()
    tables = {n: pd.read_parquet(base / f"{n}.parquet") for n in ("customer", "dose_history", "regimen")}
    spells = pd.read_parquet(part3 / "spells.parquet")
    states = pi.build_states(tables, cfg.FORECAST_ORIGIN, cfg.TRAIN_START, cfg.TEST_END, customer_ids=spells[spells["split"] == "test"]["customer_id"].head(30))
    prediction = model.predict_next(states, visit_days=np.full(len(states), 20))
    assert prediction.hazards.shape == (len(states), 731) and prediction.dose_probs["prob"].between(0, 1).all()
