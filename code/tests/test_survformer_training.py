import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from schedpred import preprocess_inputs as pi
from schedpred import survformer as sf
from schedpred import survformer_data as sd
from schedpred import survformer_sequence as ps
from schedpred import survformer_training as st

T = pd.Timestamp
ORIGIN, TRAIN_START, DATA_END = T("2025-10-31"), T("2023-11-01"), T("2026-10-31")


def test_cluster_code_imports_without_pandas():
    """The cluster has the shard folder and these files only: pandas must not be needed to import them."""
    code = ("import sys; sys.modules['pandas'] = None; import schedpred.survformer, schedpred.survformer_data, "
            "schedpred.survformer_training; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-500:]


def test_epsilon_examples_and_the_scale_from_the_total_steps():
    assert st.inverse_sigmoid_epsilon(0, 5000) == pytest.approx(0.9998, abs=1e-4)
    assert st.inverse_sigmoid_epsilon(42000, 5000) == pytest.approx(0.53, abs=0.01)
    assert st.inverse_sigmoid_epsilon(60000, 5000) == pytest.approx(0.03, abs=0.01)
    assert st.inverse_sigmoid_epsilon(100, 30) == pytest.approx(0.53, abs=0.02)
    assert st.epsilon_scale(6870) == pytest.approx(572.5) and st.epsilon_scale(68600) == pytest.approx(5716.67, abs=0.01)
    assert st.epsilon_scale(6) == 1.0  # never below 1
    # the exponent I / k ends at 12 in every run: epsilon is near zero at the end, higher in the middle of a long run
    assert st.inverse_sigmoid_epsilon(6870, st.epsilon_scale(6870)) == pytest.approx(0.0035, abs=0.0005)
    assert st.inverse_sigmoid_epsilon(68600, st.epsilon_scale(68600)) == pytest.approx(0.034, abs=0.002)
    assert st.inverse_sigmoid_epsilon(3435, st.epsilon_scale(6870)) == pytest.approx(0.59, abs=0.01)
    # with the old fixed scale of 5,000 the 50,000-customer pilot never leaves 0.999
    assert st.inverse_sigmoid_epsilon(6870, 5000) > 0.99


def test_epsilon_falls_to_one_half_after_53_percent_of_the_pilot_and_72_percent_of_the_main_run():
    assert st.share_of_training_at_half(6870) == pytest.approx(0.529, abs=0.002)
    assert st.share_of_training_at_half(68600) == pytest.approx(0.721, abs=0.002)
    for total in (6870, 68600):
        steps, eps = st.epsilon_curve(total)
        assert steps[0] == 0 and steps[-1] == total and (np.diff(eps) < 0).all() and eps[0] > 0.99
        i = int(st.share_of_training_at_half(total) * total)
        assert st.inverse_sigmoid_epsilon(i, st.epsilon_scale(total)) == pytest.approx(0.5, abs=0.01)


def test_sampled_day_follows_the_hazard():
    torch.manual_seed(0)
    h = torch.full((20000, 731), 0.01)
    day = st.sample_visit_day(h).float()
    assert day.mean().item() == pytest.approx(100, rel=0.05) and day.min().item() >= 1
    assert (st.sample_visit_day(torch.zeros(3, 731)) == 731).all()  # no visit in 730 days -> "later"


def test_calibration_by_regimen_example():
    a = {"has_visit_event": np.ones(1, np.int8), "candidate_regimen_token": np.full((1, 4), 7, np.int16),
         "candidate_is_given": np.array([[1, 0, 0, 0]], np.int8), "candidate_is_real_slot": np.ones((1, 4), bool)}
    cal = st.calibration_by_regimen(a, np.full((1, 4), 0.5), np.array([0]))
    assert cal == {7: {"n": 4, "mean_predicted": 0.5, "observed_rate": 0.25}}


def test_peak_memory_reports_the_process():
    m = st.peak_memory_mib("cpu")
    assert m["gpu_peak_mib"] == 0.0 and m["rss_peak_mib"] > 10


# one customer's candidates (illustrative): a 6-in-1 dose in progress (3 diseases), two new diseases of product 9, one new
# disease of product 4, one new disease with no known product, one disease with no series open (product 4)
DOSE_CASE = pd.DataFrame({
    "candidate_id": ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"],
    "disease": ["diphtheria", "tetanus", "polio", "flu", "pneumo", "rota", "hepa", "mening"],
    "candidate_kind": ["series_in_progress"] * 3 + ["new_disease"] * 4 + ["no_series_open"],
    "reference_dose_id": ["d1", "d1", "d1", "c4", "c5", "c6", "c7", "c8"],
    "regimen_id": [3, 3, 3, 5, 6, 7, 8, 9], "product_id": [11, 11, 11, 9, 9, 4, np.nan, 4], "dose_no": [2, 2, 2, 1, 1, 1, 1, 1],
    "prob": [0.9, 0.62, 0.41, 0.35, 0.2, 0.77, 0.05, 0.12]})


def _dose_case_arrays(case):
    kind = case.candidate_kind.map(ps.CANDIDATE_KIND_CODES).to_numpy()
    product = np.where(case.product_id.isna(), 0, case.product_id.fillna(0) + 2).astype(int)
    return (np.ones(len(case), bool), kind, case.regimen_id.to_numpy() + 2, product, case.dose_no.to_numpy())


def test_dose_groups_follow_the_doses_of_the_evaluation():
    groups = st.dose_groups(*_dose_case_arrays(DOSE_CASE))
    assert [g.tolist() for g in groups] == [[0, 1, 2], [3, 4], [5, 7], [6]]  # series, product 9, product 4, no product
    # padded slots are never a dose
    is_real = np.ones(len(DOSE_CASE), bool)
    is_real[[6, 7]] = False
    assert [g.tolist() for g in st.dose_groups(is_real, *_dose_case_arrays(DOSE_CASE)[1:])] == [[0, 1, 2], [3, 4], [5]]


@pytest.mark.parametrize("seed", range(40))
def test_the_sampled_doses_equal_those_of_the_monte_carlo_chains(seed):
    from schedpred import evaluation_chain as ec

    probs = DOSE_CASE.assign(customer_id="x")
    expected = set(ec._pick_doses(probs, "sample", 0.5, np.random.default_rng(seed), DOSE_CASE))
    slots = st.pick_dose_slots(DOSE_CASE.prob.to_numpy(), st.dose_groups(*_dose_case_arrays(DOSE_CASE)),
                               np.random.default_rng(seed))
    assert set(DOSE_CASE.candidate_id.iloc[slots]) == expected


def test_a_visit_gives_at_least_the_most_likely_dose_and_the_threshold_choice_keeps_its_old_rule():
    low = DOSE_CASE.prob.to_numpy() * 0 + np.array([0.01, 0.01, 0.01, 0.02, 0.02, 0.03, 0.001, 0.001])
    groups = st.dose_groups(*_dose_case_arrays(DOSE_CASE))

    class Never:  # a generator that draws nothing
        def random(self, n):
            return np.ones(n)

    assert st.pick_dose_slots(low, groups, Never()).tolist() == [3, 4]  # product 9: mean 0.02, the highest dose (product 4: 0.0155)
    probs = DOSE_CASE.prob.to_numpy()
    assert st.pick_dose_slots(probs, groups, None, "threshold", 0.5).tolist() == [0, 1, 5]
    assert st.pick_dose_slots(low, groups, None, "threshold", 0.5).tolist() == [5]


@pytest.fixture(scope="module")
def synthetic_shards(synthetic, tmp_path_factory):
    p3 = pi.build_all(synthetic, ORIGIN, TRAIN_START, DATA_END)
    d = ps.build_sequences(p3["visits"], p3["spells"], p3["candidates"], synthetic["customer"], p3["vaccine_disease"],
                           ORIGIN, TRAIN_START)
    folder = tmp_path_factory.mktemp("shards") / "s"
    sd.save_shards(folder, d.arrays, ps.manifest_of(d, ORIGIN, TRAIN_START), d.vocab.to_dict(), ps.build_calendar_daily())
    return d, folder, p3


def _model(folder, **kw):
    arrays, manifest, vocab, calendar = sd.load_shards(folder)
    v = manifest["vocab_sizes"]
    cfg = sf.SurvFormerConfig(d_model=16, n_layers=1, n_heads=2, d_ff=32, n_diseases=v["diseases"], n_products=v["products"],
                              n_regimens=v["regimens"], n_gap_tokens=manifest["n_gap_tokens"], **kw)
    torch.manual_seed(0)
    return sf.SurvFormer(cfg, calendar), arrays, manifest


def _quiet(*_):
    return None


def test_training_runs_logs_and_saves(synthetic_shards, tmp_path):
    d, folder, _ = synthetic_shards
    model, arrays, manifest = _model(folder)
    settings = st.TrainSettings(epochs=2, batch_size=128, max_steps_per_epoch=6, patience=3)
    hist = st.train(model, arrays, settings, tmp_path, "cpu", log=_quiet)
    assert len(hist) == 2 and all(np.isfinite(h["train_date_loss"]) for h in hist) and hist[0]["rows_replaced"] == 0
    assert (tmp_path / "best_date.pt").exists() and (tmp_path / "best_dose.pt").exists() and (tmp_path / "last.pt").exists() and not list(tmp_path.glob("*.tmp"))
    log = pd.read_csv(tmp_path / "train_log.csv")
    assert len(log) == 2 and {"seconds_batch", "seconds_sampling", "seconds_step", "seconds_valid", "gpu_peak_mib", "rss_peak_mib",
                              "learning_rate", "global_step"} <= set(log.columns)
    assert log.global_step.tolist() == [6, 12] and (log.rss_peak_mib > 0).all()
    assert hist[0]["scheduled_sampling"] == "off"
    meta = json.loads((tmp_path / "settings.json").read_text())
    assert meta["class_weights"] == "none" and meta["total_steps"] == 12 and meta["steps_per_epoch"] == 6
    assert meta["epsilon_k"] == st.epsilon_scale(12) == 1.0 and meta["encoder"] == "transformer"
    loaded = st.load_model(tmp_path / "best_date.pt", sd.load_shards(folder)[3], "cpu")
    assert sf.count_parameters(loaded) == sf.count_parameters(model)
    with pytest.raises(ValueError):  # live scheduled sampling needs a provider
        st.train(model, arrays, st.TrainSettings(epochs=1, scheduled_sampling="live"), tmp_path, "cpu", log=_quiet)


def test_a_patience_of_at_least_the_epochs_runs_every_epoch_and_is_recorded(synthetic_shards, tmp_path):
    _, folder, _ = synthetic_shards
    model, arrays, _ = _model(folder)
    hist = st.train(model, arrays, st.TrainSettings(epochs=4, batch_size=128, max_steps_per_epoch=3, patience=4), tmp_path, "cpu",
                    log=_quiet)
    assert len(hist) == 4  # early stop off: a stop needs 4 epochs without improvement after the first, so never within 4 epochs
    assert json.loads((tmp_path / "settings.json").read_text())["patience"] == 4


def test_the_epsilon_scale_is_the_total_steps_over_twelve_and_is_recorded(synthetic_shards, tmp_path):
    _, folder, _ = synthetic_shards
    model, arrays, _ = _model(folder)
    st.train(model, arrays, st.TrainSettings(epochs=2, batch_size=128, max_steps_per_epoch=12), tmp_path, "cpu", log=_quiet)
    meta = json.loads((tmp_path / "settings.json").read_text())
    assert meta["total_steps"] == 24 and meta["epsilon_k"] == 2.0  # 24 / 12


def test_a_loss_that_is_not_finite_stops_with_the_step(synthetic_shards, tmp_path):
    _, folder, _ = synthetic_shards
    model, arrays, _ = _model(folder)
    with torch.no_grad():
        model.hazard.net[2].bias.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="step 0"):
        st.train(model, arrays, st.TrainSettings(epochs=1), tmp_path, "cpu", log=_quiet)


class FakeProvider:
    """Replaces the visits by copies of the rows with a changed target, to test the scheduled sampling loop alone."""

    def __init__(self, arrays):
        self.arrays, self.calls = arrays, 0
        self.max_steps = (arrays["previous_spell_row"] >= 0).astype(np.int8)

    def can_substitute(self, row):
        return self.arrays["previous_spell_row"][row] >= 0

    def anchor(self, row, k):
        return int(self.arrays["previous_spell_row"][row])

    def start(self, anchor):
        return None

    def advance(self, state, inputs, day, slots):
        self.calls += 1
        return state, {"visit_count": np.int16(1)}

    def finish(self, row, encoded, k):
        return {"duration_days": np.int16(7)}


def test_scheduled_sampling_replaces_rows_only_with_chance_one_minus_epsilon(synthetic_shards):
    _, folder, _ = synthetic_shards
    model, arrays, _ = _model(folder)
    rows = np.where((arrays["previous_spell_row"] >= 0) & (arrays["split_code"] == 0))[0][:64]
    prov = FakeProvider(arrays)
    b = sd.gather_rows(arrays, rows)
    _, none = st.scheduled_sampling_batch(model, arrays, rows, b, prov, 1.0, np.random.default_rng(0), "cpu")
    assert none == 0 and prov.calls == 0 and (b["duration_days"] == arrays["duration_days"][rows]).all()  # epsilon 1: teacher forcing
    b = sd.gather_rows(arrays, rows)
    _, n = st.scheduled_sampling_batch(model, arrays, rows, b, prov, 0.0, np.random.default_rng(0), "cpu")
    assert n > 0 and (b["duration_days"] == 7).sum() == n  # an invalid day or a refusal leaves the true visit


class Stop(Exception):
    """Raised by the log function after a chosen epoch: the checkpoint of that epoch is already written, like a killed job."""


def _stop_after(epoch):
    def log(line):
        if line.startswith("{") and json.loads(line)["epoch"] == epoch:
            raise Stop
    return log


def _same_run(folder, run_a, run_b, live=False, encoder="transformer", lr_schedule="constant"):
    """Train 4 epochs without a stop in run_a; in run_b stop after epoch 2 and resume. Returns the two histories."""
    settings = st.TrainSettings(epochs=4, batch_size=128, max_steps_per_epoch=5, patience=10, warmup_steps=3,
                                scheduled_sampling="live" if live else "off", lr_schedule=lr_schedule)
    model, arrays, _ = _model(folder, encoder=encoder)
    provider = FakeProvider(arrays) if live else None
    straight = st.train(model, arrays, settings, run_a, "cpu", provider, log=_quiet)
    model2, arrays, _ = _model(folder, encoder=encoder)
    with pytest.raises(Stop):
        st.train(model2, arrays, settings, run_b, "cpu", provider, log=_stop_after(2))
    assert st.load_checkpoint(run_b / "last.pt")["epoch"] == 2
    model3, _, _ = _model(folder, encoder=encoder)  # a new process: a fresh model, everything comes from last.pt
    resumed = st.train(model3, arrays, settings, run_b, "cpu", provider, log=_quiet, resume=True)
    return straight, resumed, model, model3


@pytest.mark.parametrize("live,encoder,lr_schedule", [(False, "transformer", "constant"), (True, "transformer", "constant"),
                                                      (False, "gru", "constant"), (False, "transformer", "cosine"), (False, "gru", "cosine")])
def test_a_resumed_run_gives_the_result_of_a_run_without_a_stop(synthetic_shards, tmp_path, live, encoder, lr_schedule):
    _, folder, _ = synthetic_shards
    straight, resumed, model, model3 = _same_run(folder, tmp_path / "a", tmp_path / "b", live, encoder, lr_schedule)
    assert len(straight) == len(resumed) == 4
    for a, b in zip(straight, resumed):
        for key in ("epoch", "steps", "global_step", "train_date_loss", "train_dose_loss", "valid_date_loss", "valid_dose_loss",
                    "rows_replaced", "epsilon_end", "learning_rate"):
            assert a[key] == b[key], key
    for (name, x), (_, y) in zip(model.state_dict().items(), model3.state_dict().items()):
        assert torch.equal(x, y), name
    assert sum(h["rows_replaced"] for h in resumed) > 0 if live else True
    log = pd.read_csv(tmp_path / "b" / "train_log.csv")
    assert log.epoch.tolist() == [1, 2, 3, 4]  # one row per epoch, no repeated epoch after the resume
    assert json.loads((tmp_path / "b" / "settings.json").read_text())["resumed_after_epochs"] == [2]
    ma, mb = json.loads((tmp_path / "a" / "settings.json").read_text()), json.loads((tmp_path / "b" / "settings.json").read_text())
    assert (ma["best_date_epoch"], ma["best_dose_epoch"]) == (mb["best_date_epoch"], mb["best_dose_epoch"])
    for name in ("best_date.pt", "best_dose.pt"):  # the two best checkpoints are the same after the resume
        ka, kb = st.load_checkpoint(tmp_path / "a" / name), st.load_checkpoint(tmp_path / "b" / name)
        assert ka["epoch"] == kb["epoch"] and all(torch.equal(ka["model"][n], kb["model"][n]) for n in ka["model"])
    if lr_schedule == "cosine":  # the rate really decays: lower at the end than at the start of the decay
        rates = [h["learning_rate"] for h in resumed]
        assert rates[-1] < rates[0] and all(r <= 1e-3 for r in rates)


def test_the_learning_rate_scale_is_constant_or_cosine_to_ten_percent_at_the_last_step():
    assert sf.lr_scale(0, 200, 6930) == pytest.approx(0.005) and sf.lr_scale(199, 200, 6930, "cosine") == pytest.approx(1.0)
    assert sf.lr_scale(5000, 200, 6930) == 1.0  # constant after the warm-up
    assert sf.lr_scale(200, 200, 6930, "cosine") == pytest.approx(1.0)
    assert sf.lr_scale(6930, 200, 6930, "cosine") == pytest.approx(0.1)
    assert sf.lr_scale(3565, 200, 6930, "cosine") == pytest.approx(0.55, abs=1e-3)
    with pytest.raises(ValueError):
        sf.lr_scale(1, 2, 3, "linear")


def test_the_run_stops_when_both_heads_have_not_improved_for_patience_epochs(synthetic_shards, tmp_path, monkeypatch):
    """Scripted valid losses: the date loss is best at epoch 1 and then rises; the dose loss improves until epoch 3 and then rises.
    With patience 2 the date counter reaches 2 at epoch 3 and the dose counter at epoch 5, so the run stops at epoch 5 (not 3)."""
    _, folder, _ = synthetic_shards
    model, arrays, _ = _model(folder)
    script = {1: (1.0, 0.9), 2: (1.1, 0.8), 3: (1.2, 0.7), 4: (1.3, 0.75), 5: (1.4, 0.8), 6: (1.5, 0.85), 7: (1.6, 0.9)}
    calls = {"n": 0}

    def fake(*_a, **_k):
        calls["n"] += 1
        return script[calls["n"]]

    monkeypatch.setattr(st, "evaluate_loss", fake)
    hist = st.train(model, arrays, st.TrainSettings(epochs=7, batch_size=128, max_steps_per_epoch=2, patience=2), tmp_path, "cpu", log=_quiet)
    assert len(hist) == 5
    assert st.load_checkpoint(tmp_path / "best_date.pt")["epoch"] == 1 and st.load_checkpoint(tmp_path / "best_dose.pt")["epoch"] == 3
    meta = json.loads((tmp_path / "settings.json").read_text())
    assert (meta["best_date_epoch"], meta["best_dose_epoch"]) == (1, 3)
    ck = st.load_checkpoint(tmp_path / "last.pt")
    assert ck["bad"] == {"date": 4, "dose": 2} and ck["best_epoch"] == {"date": 1, "dose": 3} and ck["finished"]


def test_the_predictor_takes_hazards_from_the_date_checkpoint_and_doses_from_the_dose_checkpoint(synthetic, synthetic_shards, tmp_path):
    d, folder, _ = synthetic_shards
    model, arrays, _ = _model(folder)
    st.train(model, arrays, st.TrainSettings(epochs=1, batch_size=128, max_steps_per_epoch=5), tmp_path, "cpu", log=_quiet)
    calendar = sd.load_shards(folder)[3]
    ck = torch.load(tmp_path / "best_dose.pt", weights_only=False)
    for name in ck["model"]:  # make the dose checkpoint different from the date checkpoint
        if name.startswith(("dose.", "hazard.")) and ck["model"][name].dtype.is_floating_point:
            ck["model"][name] = ck["model"][name] + 0.5
    torch.save(ck, tmp_path / "best_dose.pt")
    states = pi.build_states(synthetic, ORIGIN, TRAIN_START, DATA_END)[:6]
    both = st.SurvFormerPredictor.from_run(tmp_path, folder)
    date_only = st.SurvFormerPredictor(st.load_model(tmp_path / "best_date.pt", calendar, "cpu"), both.vocab, both.seq_config)
    dose_only = st.SurvFormerPredictor(st.load_model(tmp_path / "best_dose.pt", calendar, "cpu"), both.vocab, both.seq_config)
    p, pd_, po = both.predict_next(states), date_only.predict_next(states), dose_only.predict_next(states)
    assert both.dose_model is not None
    assert np.allclose(p.hazards, pd_.hazards, atol=1e-6) and not np.allclose(p.hazards, po.hazards, atol=1e-6)
    key = ["customer_id", "candidate_id", "disease"]
    a, b, c = (x.dose_probs.sort_values(key).reset_index(drop=True) for x in (p, pd_, po))
    assert not np.allclose(a.prob, b.prob, atol=1e-4)  # not the doses of the date checkpoint
    days = np.array([5, 40, 100, 200, 300, 600])  # the dose probabilities come from the dose checkpoint at the same given days
    a2 = both.predict_with_days(states, days).dose_probs.sort_values(key).reset_index(drop=True)
    c2 = dose_only.predict_with_days(states, days).dose_probs.sort_values(key).reset_index(drop=True)
    assert np.allclose(a2.prob, c2.prob, atol=1e-5)


def test_a_run_with_only_best_pt_is_still_read(synthetic, synthetic_shards, tmp_path):
    d, folder, _ = synthetic_shards
    model, arrays, _ = _model(folder)
    st.train(model, arrays, st.TrainSettings(epochs=1, batch_size=128, max_steps_per_epoch=5), tmp_path, "cpu", log=_quiet)
    (tmp_path / "best_date.pt").rename(tmp_path / "best.pt")
    (tmp_path / "best_dose.pt").unlink()
    states = pi.build_states(synthetic, ORIGIN, TRAIN_START, DATA_END)[:4]
    old = st.SurvFormerPredictor.from_run(tmp_path, folder)
    assert old.dose_model is None and len(old.predict_next(states).customer_ids) == 4
    m1, m2 = st.load_run_models(tmp_path, sd.load_shards(folder)[3], "cpu")
    assert m1 is m2


def test_resume_refuses_other_settings_and_a_finished_run_is_not_trained_again(synthetic_shards, tmp_path):
    _, folder, _ = synthetic_shards
    model, arrays, _ = _model(folder)
    settings = st.TrainSettings(epochs=2, batch_size=128, max_steps_per_epoch=3)
    st.train(model, arrays, settings, tmp_path, "cpu", log=_quiet)
    other = st.TrainSettings(epochs=2, batch_size=64, max_steps_per_epoch=3)
    with pytest.raises(ValueError, match="batch_size"):
        st.train(model, arrays, other, tmp_path, "cpu", log=_quiet, resume=True)
    before = (tmp_path / "last.pt").stat().st_mtime_ns
    again = st.train(model, arrays, settings, tmp_path, "cpu", log=_quiet, resume=True)
    assert len(again) == 2 and (tmp_path / "last.pt").stat().st_mtime_ns == before
    fresh = st.train(model, arrays, settings, tmp_path / "x", "cpu", log=_quiet, resume=True)  # no checkpoint: starts from epoch 1
    assert len(fresh) == 2


def test_the_same_seed_repeats_and_another_seed_differs(synthetic_shards, tmp_path):
    _, folder, _ = synthetic_shards
    losses = {}
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        model, arrays, _ = _model(folder)
        h = st.train(model, arrays, st.TrainSettings(epochs=2, batch_size=128, max_steps_per_epoch=5, seed=seed), tmp_path / name,
                     "cpu", log=_quiet)
        losses[name] = [x["train_date_loss"] for x in h]
    assert losses["a"] == losses["b"] and losses["a"] != losses["c"]


def test_predict_next_gives_a_valid_next_visit_prediction(synthetic, synthetic_shards):
    d, folder, _ = synthetic_shards
    model, _, _ = _model(folder)
    states = pi.build_states(synthetic, ORIGIN, TRAIN_START, DATA_END)[:10]
    pred = st.predict_next(model, states, d.vocab, d.config)
    assert pred.hazards.shape == (10, 731) and (pred.hazards[:, -1] == 1).all() and pred.dose_probs.prob.between(0, 1).all()
    assert len(pred.dose_probs) == sum(len(s.candidates) for s in states)  # one row per candidate disease
    again = st.predict_next(model, states, d.vocab, d.config, day=100)
    assert np.allclose(again.hazards, pred.hazards)  # the hazards do not depend on the day of the dose queries
    small = ps.SequenceConfig(max_candidates=2)
    split = st.predict_next(model, states, d.vocab, small)
    key = ["customer_id", "candidate_id", "disease"]
    a1 = pred.dose_probs.sort_values(key).reset_index(drop=True)
    a2 = split.dose_probs.sort_values(key).reset_index(drop=True)
    assert len(a1) == len(a2) and np.allclose(a1.prob, a2.prob, atol=1e-5)  # splitting into rows changes nothing


def test_predict_next_takes_one_day_per_state_like_the_hazard_model(synthetic, synthetic_shards, tmp_path):
    d, folder, _ = synthetic_shards
    model, arrays, _ = _model(folder)
    st.train(model, arrays, st.TrainSettings(epochs=1, batch_size=128, max_steps_per_epoch=20), tmp_path, "cpu", log=_quiet)
    states = pi.build_states(synthetic, ORIGIN, TRAIN_START, DATA_END)[:6]
    predictor = st.SurvFormerPredictor.from_run(tmp_path, folder)
    days = np.array([5, 40, 100, 200, 300, 600])
    pred = predictor.predict_next(states, visit_days=days)
    key = ["customer_id", "candidate_id", "disease"]
    for j in (0, 3, 5):  # state j alone with its own day gives the rows of state j in the array call
        alone = predictor.predict_next([states[j]], visit_days=days[j:j + 1])
        mine = pred.dose_probs[pred.dose_probs.customer_id == states[j].customer_id].sort_values(key).reset_index(drop=True)
        assert np.allclose(alone.dose_probs.sort_values(key).reset_index(drop=True).prob, mine.prob, atol=1e-6)
    same = predictor.predict_next(states, visit_days=np.full(6, 100))
    scalar = predictor.predict_next(states, visit_days=100)
    assert np.allclose(same.dose_probs.prob, scalar.dose_probs.prob)
    median = predictor.predict_next(states)  # without days: the median day of each state
    assert not np.allclose(median.dose_probs.prob, pred.dose_probs.prob)  # the due dates read against another day
    assert np.allclose(median.hazards, pred.hazards) and predictor.predict_next(states[0]).hazards.shape == (1, 731)


def _write_inputs(d, p3, tmp_path):
    spells_file = tmp_path / "spells.parquet"
    p3["spells"].to_parquet(spells_file)
    map_file = tmp_path / "row_map.parquet"
    d.row_map.to_parquet(map_file)
    return spells_file, map_file


def test_train_script_and_join_script_run_end_to_end(synthetic, synthetic_shards, tmp_path):
    d, folder, p3 = synthetic_shards
    spells_file, map_file = _write_inputs(d, p3, tmp_path)
    run = tmp_path / "run"
    cmd = [sys.executable, "scripts/survformer_train.py", "--shards-dir", str(folder), "--device", "cpu", "--epochs", "2",
           "--max-steps", "3", "--size", "small", "--run-dir", str(run), "--sample", "synthetic_sample",
           "--code-commit", "abc1234", "--origin", "2025-10-31", "--valid-replaced-rows", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    meta = json.loads((run / "settings.json").read_text())
    assert meta["code_commit"] == "abc1234" and meta["sample"] == "synthetic_sample" and meta["shards"] == folder.name
    assert meta["mode"] == "teacher forcing" and meta["seed"] == 42 and meta["origin"] == "2025-10-31" and meta["batch_size"] == 512
    assert meta["epsilon_k"] == 1.0 and meta["total_steps"] == 6
    summary = json.loads((run / "run_summary.json").read_text())
    assert summary["rss_peak_mib"] > 0 and summary["seconds_per_step"] > 0 and set(summary["seconds_by_phase"]) == {"batch", "sampling", "step", "valid"}
    assert (run / "calibration_by_regimen.json").exists() and (run / "valid_predictions.npz").exists() and (run / "last.pt").exists()
    assert not (run / "thresholds.json").exists()  # the thresholds are chosen on this computer by the join script
    assert list(run.glob("predictions_*.npz"))
    # the same command with --resume does not train again
    r = subprocess.run(cmd + ["--resume"], capture_output=True, text=True)
    assert r.returncode == 0 and "resumed from last.pt after epoch 2" in r.stdout, r.stderr[-800:]
    out = tmp_path / "results"
    join = [sys.executable, "scripts/survformer_join.py", "--run-dir", str(run), "--row-map", str(map_file), "--spells",
            str(spells_file), "--results-dir", str(out), "--origin", "2025-10-31", "--vocab", str(folder / "vocab.json")]
    r = subprocess.run(join, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    thr = json.loads((run / "thresholds.json").read_text())  # the format of the hazard model: "all" and the age groups with their own
    assert "all" in thr and all(0 < v <= 1 for v in thr.values())
    assert json.loads((out / "thresholds.json").read_text()) == thr  # the run folder of evaluation_run.py holds the thresholds too
    table = pd.read_csv(out / "thresholds_by_age_group.csv")
    assert {"age_bin", "n_positive_doses", "n_customers", "threshold", "uses_common_threshold"} <= set(table.columns)
    nv = pd.read_parquet(out / "predictions" / "next_visit.parquet")
    dp = pd.read_parquet(out / "predictions" / "dose_probs.parquet")
    assert list(nv.columns[:5]) == ["model", "customer_id", "origin", "chain_step", "days_waited_at_origin"]
    assert list(nv.columns[5:7]) == ["hazard_001", "hazard_002"] and nv.shape[1] == 5 + 731
    assert list(dp.columns) == ["model", "customer_id", "origin", "chain_step", "candidate_id", "disease", "prob", "predicted"]
    assert nv.customer_id.is_unique and set(dp.customer_id) <= set(nv.customer_id) and dp.predicted.isin([0, 1]).all()
    assert dp.duplicated(["customer_id", "disease"]).sum() == 0  # one row per candidate disease
    first_test = int(((d.arrays["split_code"] == 2) & (d.arrays["candidate_chunk"] == 0)).sum())
    assert len(nv) == first_test
    # the predicted flag follows the threshold of the age group
    lab = np.array(ps.config.AGE_BIN_LABELS)
    age = d.row_map.set_index("customer_id").loc[nv.customer_id].age_group.to_numpy()
    thr_row = np.array([thr.get(g, thr["all"]) for g in lab[age.astype(int)]])
    per_customer = dp.assign(thr=dp.customer_id.map(dict(zip(nv.customer_id, thr_row))))
    assert ((per_customer.prob >= per_customer.thr).astype(int) == per_customer.predicted).all()


def test_the_train_script_needs_the_origin_of_the_shards_and_refuses_live_sampling_here(synthetic_shards, tmp_path):
    _, folder, _ = synthetic_shards
    base = [sys.executable, "scripts/survformer_train.py", "--shards-dir", str(folder), "--device", "cpu", "--epochs", "1",
            "--max-steps", "1", "--size", "small", "--run-dir", str(tmp_path / "r"), "--no-predict"]
    assert subprocess.run(base, capture_output=True, text=True).returncode != 0  # --origin is required
    wrong = subprocess.run(base + ["--origin", "2024-10-31"], capture_output=True, text=True)
    assert wrong.returncode != 0 and "origin of the shards" in (wrong.stderr + wrong.stdout)
    live = subprocess.run(base + ["--origin", "2025-10-31", "--scheduled-sampling", "live"], capture_output=True, text=True)
    assert live.returncode != 0 and "cluster" in (live.stderr + live.stdout)


def test_shard_script_writes_anonymous_shards_and_stops_on_a_forbidden_word(synthetic, synthetic_shards, tmp_path):
    d, _, p3 = synthetic_shards
    src = tmp_path / "p3"
    src.mkdir()
    for name, table in p3.items():
        table.to_parquet(src / f"{name}.parquet")
    synthetic["customer"].to_parquet(src / "customer.parquet")
    args = [sys.executable, "scripts/survformer_shards.py", "--part3-dir", str(src), "--out-dir", str(tmp_path / "shards"),
            "--map-dir", str(tmp_path / "map"), "--raw-dir", str(tmp_path / "no_raw"), "--max-visits", "8", "--max-candidates", "4",
            "--origin", "2025-10-31"]
    no_origin = [a for a in args if a not in ("--origin", "2025-10-31")]
    assert subprocess.run(no_origin + ["--forbid", "zzz-not-there"], capture_output=True, text=True).returncode != 0
    r = subprocess.run(args + ["--forbid", "zzz-not-there"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    manifest = json.loads((tmp_path / "shards" / "manifest.json").read_text())
    assert manifest["format"] == "survformer_shards_v2" and manifest["origin"] == "2025-10-31"
    assert manifest["config"]["max_visits"] == 8 and manifest["config"]["max_candidates"] == 4
    assert (tmp_path / "map" / "row_map.parquet").exists() and not (tmp_path / "shards" / "row_map.parquet").exists()
    assert "truncation" in manifest["stats"] and "customers_with_history_cut" in manifest["stats"]
    assert {"seconds", "peak_memory_mib", "size_on_disk_mib"} <= set(manifest["build"]) and manifest["build"]["peak_memory_mib"] > 0
    assert sd.identifier_problems(tmp_path / "shards") == []
    word = json.loads((tmp_path / "shards" / "vocab.json").read_text())["diseases"][0]
    r = subprocess.run(args + ["--forbid", word], capture_output=True, text=True)
    assert r.returncode != 0 and "forbidden names found" in (r.stderr + r.stdout)


def test_the_shard_script_writes_the_numeric_pack_next_to_the_shards(synthetic, synthetic_shards, tmp_path):
    d, _, p3 = synthetic_shards
    src = tmp_path / "p3"
    src.mkdir()
    for name, table in p3.items():
        table.to_parquet(src / f"{name}.parquet")
    for name in ("customer", "dose_history", "regimen"):
        synthetic[name].to_parquet(src / f"{name}.parquet")
    base = [sys.executable, "scripts/survformer_shards.py", "--part3-dir", str(src), "--out-dir", str(tmp_path / "shards"),
            "--map-dir", str(tmp_path / "map"), "--raw-dir", str(tmp_path / "no_raw"), "--origin", "2025-10-31"]
    assert subprocess.run(base, capture_output=True, text=True).returncode == 0
    r = subprocess.run(base + ["--numeric-only", "--numeric-dir", str(tmp_path / "numeric"), "--customers-per-group", "300"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    pack, tables, meta = sd.load_numeric_pack(tmp_path / "numeric")
    rm = pd.read_parquet(tmp_path / "map" / "row_map.parquet")
    wanted = set(rm.row_index[(rm.split_code < 2) & (rm.candidate_chunk == 0)])
    assert set(pack["row_index"]) <= wanted and len(pack["row_index"]) > 0.8 * len(wanted)  # a row without a provider visit has no state
    assert (np.diff(pack["row_index"]) > 0).all() and meta["build"]["identifier_check"] == "no match"
    assert {"seconds", "peak_memory_mib", "size_on_disk_mib", "steps"} <= set(meta["build"])
    assert sd.identifier_problems(tmp_path / "numeric") == []
    # the pack built in groups of 300 customers equals the pack built in one pass, array by array
    r = subprocess.run(base + ["--numeric-only", "--numeric-dir", str(tmp_path / "numeric_one")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    one = sd.load_numeric_pack(tmp_path / "numeric_one")[0]
    assert meta["build"]["states"] == len(one["row_index"]) and [s["calls"] for s in meta["build"]["steps"] if s["step"] == "pack_group"][0] > 1
    assert set(one) == set(pack) and all(np.array_equal(one[k], pack[k]) and one[k].dtype == pack[k].dtype for k in one)
    # joining packs of shuffled groups gives the pack of all states packed at once in row_index order
    states = [sd.unpack_numeric_state(one, i, tables) for i in range(len(one["row_index"]))]
    direct = sd.pack_numeric_states(states, one["row_index"], one["planned_dose_created_day"].shape[1])
    order = np.random.default_rng(0).permutation(len(states))
    groups = [order[:5], order[5:5], order[5:40], order[40:]]  # one group is empty
    joined = sd.join_numeric_packs([sd.pack_numeric_states([states[i] for i in g], one["row_index"][g], direct["planned_dose_created_day"].shape[1])
                                    for g in groups])
    assert all(np.array_equal(joined[k], direct[k]) and joined[k].dtype == direct[k].dtype for k in direct)


def test_predict_with_days_gives_the_dose_probabilities_at_each_day_for_every_candidate(synthetic, synthetic_shards, tmp_path):
    d, folder, _ = synthetic_shards
    model, arrays, _ = _model(folder)
    st.train(model, arrays, st.TrainSettings(epochs=1, batch_size=128, max_steps_per_epoch=20), tmp_path, "cpu", log=_quiet)
    predictor = st.SurvFormerPredictor.from_run(tmp_path, folder)
    states = pi.build_states(synthetic, ORIGIN, TRAIN_START, DATA_END)[:12]
    early, late = np.full(12, 5), np.full(12, 600)
    p_early, p_late = predictor.predict_with_days(states, early), predictor.predict_with_days(states, late)
    # the order follows the states and every candidate of every customer is there
    assert list(p_early.customer_ids) == [s.customer_id for s in states]
    expected = sorted((s.customer_id, c) for s in states for c in s.candidates.candidate_id)
    assert sorted(zip(p_early.dose_probs.customer_id, p_early.dose_probs.candidate_id)) == expected
    assert sorted(zip(p_late.dose_probs.customer_id, p_late.dose_probs.candidate_id)) == expected
    # another day changes the distance to the due date, so the probabilities change; the hazards do not
    key = ["customer_id", "candidate_id"]
    a = p_early.dose_probs.sort_values(key).reset_index(drop=True)
    b = p_late.dose_probs.sort_values(key).reset_index(drop=True)
    assert (a.prob - b.prob).abs().max() > 1e-6 and np.allclose(p_early.hazards, p_late.hazards)
    # one day per state: a mixed call equals the single calls
    mixed = predictor.predict_with_days(states, np.where(np.arange(12) % 2 == 0, 5, 600)).dose_probs.sort_values(key).reset_index(drop=True)
    for j in (0, 1):
        only = mixed[mixed.customer_id == states[j].customer_id].reset_index(drop=True)
        ref = (a if j % 2 == 0 else b)
        ref = ref[ref.customer_id == states[j].customer_id].reset_index(drop=True)
        assert np.allclose(only.prob, ref.prob, atol=1e-6)
    with pytest.raises(ValueError):
        predictor.predict_with_days(states, [5, 6])
