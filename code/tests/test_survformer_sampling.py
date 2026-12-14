"""The numeric provider of live scheduled sampling (survformer_sampling.py) against the table version on the Mac.

For random training rows, the state at the start of the previous spell is moved forward by a predicted visit in two ways:
due_dates.update_candidates + survformer_sequence.encode_states (Mac, pandas) and NumericProvider.substitute (cluster,
numpy). Every array must be equal. The real-data tests use the 50,000-customer pilot and are skipped when its files are absent.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch

from schedpred import config
from schedpred import due_dates as dd
from schedpred import preprocess_inputs as pi
from schedpred import survformer as sf
from schedpred import survformer_data as sd
from schedpred import survformer_sampling as ss
from schedpred import survformer_sequence as ps
from schedpred import survformer_training as st

T = pd.Timestamp
ORIGIN, TRAIN_START, DATA_END = T("2025-10-31"), T("2023-11-01"), T("2026-10-31")
PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"
PILOT = {"shards": PROCESSED / "survformer_shards" / "pilot_50000", "numeric": PROCESSED / "survformer_shards" / "pilot_50000_numeric",
         "map": PROCESSED / "survformer_map" / "pilot_50000" / "row_map.parquet", "spells": PROCESSED / "part3_sample_50000" / "spells.parquet"}
COMPARED = ("history_visit_day_number", "history_gap_token", "history_source_code", "history_customer_type",
            "history_disease_tokens", "history_product_tokens", "history_is_real_visit",
            *(name for name, _, _ in ps.CANDIDATE_ARRAYS), "candidate_is_real_slot",
            "start_day_number", "age_days", "age_group", "customer_type_at_start", "visit_count", "days_waited_at_origin")


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def _read(path, customers=None):
    flt = [("customer_id", "in", list(customers))] if customers is not None else None
    return pq.read_table(path, filters=flt).to_pandas(ignore_metadata=True)


def _anchor_states(tables, anchors):
    """CustomerState at each anchor (customer_id, step_date, row_index), keyed by row_index, like numeric_states_of_anchors."""
    states = pi.states_at(tables, anchors[["customer_id", "step_date"]], ORIGIN, DATA_END)
    index = {(s.customer_id, pd.Timestamp(s.step_date).normalize()): s for s in states}
    return {int(r.row_index): index[(r.customer_id, pd.Timestamp(r.step_date).normalize())] for r in anchors.itertuples()
            if (r.customer_id, pd.Timestamp(r.step_date).normalize()) in index}


def _compare_rows(provider, arrays, vocab, cfg, regimen, states, rows, rng):
    """Substitute each row in both versions and count differing cells. Returns (rows compared, cells, differences, notes)."""
    vocab_obj = ps.Vocabulary.from_dict(vocab)
    epoch = T("2020-01-01")
    compared = cells = 0
    differences, notes = [], {"history_of_previous_row_differs": 0, "mac_state_has_a_visit_after_its_step_date": 0}
    for row in rows:
        previous = int(arrays["previous_spell_row"][row])
        state0 = states.get(previous)
        if state0 is None:
            continue
        # the history the provider starts from must be the Mac history of the state (a check of the shards and the pack)
        before = ps.encode_states([state0], vocab_obj, cfg)
        if any(not np.array_equal(before[n][0], arrays[n][previous]) for n in COMPARED if n.startswith("history_")):
            notes["history_of_previous_row_differs"] += 1
        start = int(arrays["start_day_number"][previous])
        room = int(arrays["start_day_number"][row]) + int(arrays["duration_days"][row]) - start - 1
        if room < 1:
            continue
        day = int(rng.integers(1, min(room, 200) + 1))
        real = np.where(arrays["candidate_is_real_slot"][previous] & (arrays["candidate_disease_token"][previous] >= 2))[0]
        slots = rng.choice(real, size=int(rng.integers(1, min(3, len(real)) + 1)), replace=False)
        names = {vocab["diseases"][int(t) - 2] for t in arrays["candidate_disease_token"][previous][slots]}
        ids = list(state0.candidates.candidate_id[state0.candidates.disease.isin(names)])
        visit_date = epoch + pd.Timedelta(days=start + day)
        mac = ps.encode_states([dd.update_candidates(state0, visit_date, ids, regimen)], vocab_obj, cfg)
        cluster = provider.substitute(int(row), day, slots)
        assert cluster is not None, row
        # Known difference, outside this file: states_at keeps an external visit dated after the step date when its entry
        # date is on or before it (entry before the visit). The shards drop it (history_window uses the later of the two
        # dates), so the provider does too (history of the previous row only, as agreed); encode_states after
        # update_candidates shows it once the predicted day passes its date. Such rows are counted, not compared.
        late = state0.visits[(state0.visits.visit_date > state0.step_date) & (state0.visits.visit_date <= visit_date)]
        if len(late):
            notes["mac_state_has_a_visit_after_its_step_date"] += 1
            continue
        for name in COMPARED:
            expected, actual = np.asarray(mac[name][0]), np.asarray(cluster[name])
            same = np.isclose(expected.astype(float), actual.astype(float), atol=1e-6, rtol=0)
            cells += same.size
            if not same.all():
                differences.append((int(row), name, expected.tolist(), actual.tolist()))
        compared += 1
    return compared, cells, differences, notes


def _small_model(arrays_manifest_calendar):
    arrays, manifest, vocab, calendar = arrays_manifest_calendar
    v = manifest["vocab_sizes"]
    cfg = sf.SurvFormerConfig(d_model=16, n_layers=1, n_heads=2, d_ff=32, n_diseases=v["diseases"], n_products=v["products"],
                              n_regimens=v["regimens"], n_gap_tokens=manifest["n_gap_tokens"], n_calendar=manifest["calendar_features"])
    torch.manual_seed(0)
    return sf.SurvFormer(cfg, calendar)


def _live_run(loaded, provider, run_dir):
    """A short live run where epsilon is almost 0 from the first step (epsilon_k 0.001), so rows are replaced."""
    model = _small_model(loaded)
    settings = st.TrainSettings(epochs=2, batch_size=64, max_steps_per_epoch=3, warmup_steps=1, scheduled_sampling="live",
                                epsilon_k=0.001)
    return st.train(model, loaded[0], settings, run_dir, "cpu", provider, log=lambda *_: None)


# ---------------------------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_setup(synthetic, tmp_path_factory):
    """Shards, numeric pack and Mac states of the synthetic data (in a temporary folder)."""
    p3 = pi.build_all(synthetic, ORIGIN, TRAIN_START, DATA_END)
    d = ps.build_sequences(p3["visits"], p3["spells"], p3["candidates"], synthetic["customer"], p3["vaccine_disease"],
                           ORIGIN, TRAIN_START)
    folder = tmp_path_factory.mktemp("sampling") / "shards"
    sd.save_shards(folder, d.arrays, ps.manifest_of(d, ORIGIN, TRAIN_START), d.vocab.to_dict(), ps.build_calendar_daily())
    rm = d.row_map[(d.row_map.split_code < 2) & (d.row_map.candidate_chunk == 0)]
    anchors = rm.merge(p3["spells"][["spell_id", "start_date"]], on="spell_id").rename(columns={"start_date": "step_date"})
    tables = {"customer": synthetic["customer"], "dose_history": synthetic["dose_history"], "regimen": synthetic["regimen"]}
    tables_n, names = dd.numeric_regimen_tables(synthetic["regimen"], ORIGIN)
    numeric, rows = ps.numeric_states_of_anchors(tables, anchors[["customer_id", "step_date", "row_index"]], ORIGIN, DATA_END,
                                                 tables_n, names)
    order = np.argsort(rows)
    numeric_dir = folder.with_name("shards_numeric")
    sd.save_numeric_pack(numeric_dir, sd.pack_numeric_states([numeric[i] for i in order], np.array(rows)[order], len(names)),
                         tables_n, names, str(ORIGIN.date()))
    loaded = sd.load_shards(folder)
    provider = ss.load_provider(numeric_dir, loaded[0], loaded[1], loaded[2])
    states = _anchor_states(tables, anchors[["customer_id", "step_date", "row_index"]])
    return loaded, provider, states, synthetic["regimen"], folder


def test_the_copied_constants_equal_their_originals():
    assert ss.GAP_BOUNDS == ps.GAP_BOUNDS and ss.DAYS_PER_MONTH == ps.DAYS_PER_MONTH
    assert ss.AGE_BIN_EDGES_MONTHS == config.AGE_BIN_EDGES_MONTHS
    from schedpred import due_dates_numeric as dn
    assert [ss.SHARD_KIND_CODE[i] for i in range(3)] == [ps.CANDIDATE_KIND_CODES[n] for n in dn.KIND_NAMES]
    assert {n: i for i, n in enumerate(dn.CUSTOMER_TYPE_NAMES)} == ps.TYPE_CODES
    assert set(ss.INT16_CANDIDATE_ARRAYS) == {n for n, _, t in ps.CANDIDATE_ARRAYS if t == np.int16}
    days = np.array([0, 1, 2, 3, 36, 730, 731, 5000])
    assert [ss.gap_token(int(g)) for g in days] == ps.gap_token(days).tolist()
    ages = np.arange(0, 30000, 7)
    assert [ss.age_group(int(a)) for a in ages] == ps.age_group_of(ages).tolist()


def test_the_sampling_code_imports_without_pandas():
    code = "import sys; sys.modules['pandas'] = None; import schedpred.survformer_sampling; print('ok')"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-500:]


def test_the_provider_equals_the_mac_encoder_on_the_synthetic_data(synthetic_setup):
    loaded, provider, states, regimen, _ = synthetic_setup
    arrays, manifest, vocab, _ = loaded
    candidates = np.where(provider.is_substitutable)[0]
    rows = np.random.default_rng(3).choice(candidates, size=min(300, len(candidates)), replace=False)
    compared, cells, differences, notes = _compare_rows(provider, arrays, vocab, ps.SequenceConfig(**manifest["config"]),
                                                        regimen, states, rows, np.random.default_rng(4))
    print(f"\nsynthetic: {compared} rows, {cells} cells, {len(differences)} differences, {notes}")
    assert compared >= 100 and not differences, differences[:5]
    assert notes["history_of_previous_row_differs"] == 0


def test_the_labels_count_from_the_predicted_day(synthetic_setup):
    loaded, provider, _, _, _ = synthetic_setup
    arrays = loaded[0]
    row = int(np.where(provider.is_substitutable & (arrays["candidate_is_given"].sum(1) > 0))[0][0])
    previous = int(arrays["previous_spell_row"][row])
    next_true = int(arrays["start_day_number"][row]) + int(arrays["duration_days"][row])
    slot = int(np.where(arrays["candidate_is_real_slot"][previous] & (arrays["candidate_disease_token"][previous] >= 2))[0][0])
    out = provider.substitute(row, 1, [slot])
    assert out["duration_days"] == next_true - (int(arrays["start_day_number"][previous]) + 1)
    given_before = set(arrays["candidate_disease_token"][row][arrays["candidate_is_given"][row] == 1].tolist())
    given_after = set(out["candidate_disease_token"][out["candidate_is_given"] == 1].tolist())
    assert given_after <= given_before and out["has_visit_event"] == arrays["has_visit_event"][row]


def _late_case(provider, arrays, event):
    """A substitutable row whose next spell (same split) exists and ends with a visit (event 1) or is censored (event 0)."""
    nxt = provider.next_row
    ok = provider.is_substitutable & (nxt >= 0) & arrays["has_visit_event"].astype(bool)
    ok[ok] &= (arrays["split_code"][nxt[ok]] == arrays["split_code"][ok]) & (arrays["has_visit_event"][nxt[ok]] == event) \
        & (arrays["duration_days"][nxt[ok]] >= 2)
    return int(np.where(ok)[0][0])


@pytest.mark.parametrize("event", [1, 0])
def test_a_late_guess_takes_the_first_true_visit_after_the_predicted_day(synthetic_setup, event):
    loaded, provider, _, _, _ = synthetic_setup
    a = loaded[0]
    row = _late_case(provider, a, event)
    previous, nxt = int(a["previous_spell_row"][row]), int(provider.next_row[row])
    end = lambda r: int(a["start_day_number"][r]) + int(a["duration_days"][r])
    slot = int(np.where(a["candidate_is_real_slot"][previous] & (a["candidate_disease_token"][previous] >= 2))[0][0])
    provider.take_counts()
    # the predicted visit falls on the next true visit of the row: the target is the end of the spell after it
    day = end(row) - int(a["start_day_number"][previous])
    out = provider.substitute(row, day, [slot])
    assert out is not None and out["duration_days"] == end(nxt) - end(row) and out["has_visit_event"] == event
    if event:
        given = set(a["candidate_disease_token"][nxt][a["candidate_is_given"][nxt] == 1].tolist())
        assert set(out["candidate_disease_token"][out["candidate_is_given"] == 1].tolist()) <= given
    else:
        assert out["candidate_is_given"].sum() == 0
    counts = provider.take_counts()
    assert counts["late_guess"] == 1 and counts["substituted"] == counts["substituted_k1"] == 1
    # past the end of the customer's data (event 0: the censoring day; event 1: no spell after nxt in the data is used here)
    if not event:
        assert provider.substitute(row, end(nxt) - int(a["start_day_number"][previous]), [slot]) is None
        assert provider.take_counts()["refused_after_data_end"] == 1


def test_several_predicted_visits_keep_the_dates_in_order(synthetic_setup):
    loaded, provider, _, _, _ = synthetic_setup
    a = loaded[0]
    rows = np.where(provider.max_steps == 3)[0][:20]
    assert len(rows) > 0
    for row in rows:
        anchor = provider.anchor(int(row), 3)
        assert anchor == int(a["previous_spell_row"][a["previous_spell_row"][a["previous_spell_row"][row]]])
        state, inputs = provider.start(anchor), provider.row_inputs(anchor)
        days = [int(a["start_day_number"][anchor])]
        for gap in (5, 30, 3):
            slot = int(np.where(inputs["candidate_is_real_slot"])[0][0])
            step = provider.advance(state, inputs, gap, [slot])
            assert step is not None
            state, out = step
            inputs = {**inputs, **out}
            days.append(days[-1] + gap)
            assert int(out["start_day_number"]) == days[-1] and int(state.step_day) + provider.day_offset == days[-1]
        history = inputs["history_visit_day_number"][inputs["history_is_real_visit"].astype(bool)]
        assert (np.diff(history) >= 0).all() and history[-3:].tolist() == days[1:]
        assert (inputs["history_source_code"][-3:] == ss.SOURCE_CODE_PROVIDER).all()
        assert int(inputs["visit_count"]) == int(a["visit_count"][anchor]) + 3
        labels = provider.finish(int(row), inputs, 3)
        if labels is not None:
            assert labels["duration_days"] > 0


def test_a_short_live_run_on_the_synthetic_data_replaces_rows(synthetic_setup, tmp_path):
    loaded, provider, _, _, _ = synthetic_setup
    history = _live_run(loaded, provider, tmp_path / "run")
    assert len(history) == 2 and sum(h["rows_replaced"] for h in history) > 0
    assert all(np.isfinite(h["train_date_loss"]) and np.isfinite(h["train_dose_loss"]) for h in history)


def test_training_and_validation_rows_of_any_length_can_be_substituted(synthetic_setup):
    loaded, provider, _, _, _ = synthetic_setup
    a = loaded[0]
    previous = a["previous_spell_row"].astype(np.int64)
    expected = ((a["split_code"] < 2) & (a["candidate_chunk"] == 0) & (previous >= 0)
                & (provider.state_position[np.maximum(previous, 0)] >= 0))
    assert (provider.is_substitutable == expected).all()  # no condition on the length of the spell
    assert (provider.is_substitutable & (a["split_code"] == 1)).any() and not (provider.is_substitutable & (a["split_code"] == 2)).any()
    # up to 3 visits back, each needing the packed state of the spell before it
    assert set(np.unique(provider.max_steps)) <= {0, 1, 2, 3} and (provider.max_steps == 3).any()
    two = provider.max_steps >= 2
    assert (provider.state_position[previous[previous[two]]] >= 0).all()
    # a predicted visit one day before the next true visit keeps the target of the row
    row = int(np.where(provider.is_substitutable)[0][0])
    previous_day = int(a["start_day_number"][previous[row]])
    next_true = int(a["start_day_number"][row]) + int(a["duration_days"][row])
    slot = int(np.where(a["candidate_is_real_slot"][previous[row]])[0][0])
    provider.take_counts()
    assert provider.substitute(row, next_true - 1 - previous_day, [slot])["duration_days"] == 1
    counts = provider.take_counts()
    assert counts["substituted"] == 1 and counts["late_guess"] == 0
    assert sum(provider.counts.values()) == 0  # take_counts starts again at 0


def test_sampling_counts_the_predictions_that_are_refused(synthetic_setup, monkeypatch):
    loaded, provider, _, _, _ = synthetic_setup
    arrays = loaded[0]
    model = _small_model(loaded)
    rows = np.where(provider.is_substitutable & (arrays["split_code"] == 0))[0][:32]
    provider.take_counts()
    monkeypatch.setattr(st, "sample_visit_day", lambda h, g=None: torch.full((h.shape[0],), 731))
    _, n = st.scheduled_sampling_batch(model, arrays, rows, sd.gather_rows(arrays, rows), provider, 0.0,
                                       np.random.default_rng(0), "cpu", max_steps=1)
    assert n == 0 and provider.take_counts()["refused_after_730_days"] == len(rows)
    # censored rows: a predicted visit after the censoring day has no label
    censored = np.where(provider.is_substitutable & (arrays["split_code"] == 0) & (arrays["has_visit_event"] == 0)
                        & (arrays["start_day_number"] + arrays["duration_days"]
                           - arrays["start_day_number"][arrays["previous_spell_row"]] <= 730))[0][:32]
    monkeypatch.setattr(st, "sample_visit_day", lambda h, g=None: torch.full((h.shape[0],), 730))
    _, n = st.scheduled_sampling_batch(model, arrays, censored, sd.gather_rows(arrays, censored), provider, 0.0,
                                       np.random.default_rng(0), "cpu", max_steps=1)
    assert n == 0 and provider.take_counts()["refused_after_data_end"] == len(censored) > 0


def test_a_batch_replaces_up_to_three_visits_and_counts_the_rows_by_steps(synthetic_setup):
    loaded, provider, _, _, _ = synthetic_setup
    arrays = loaded[0]
    model = _small_model(loaded)
    rows = np.where(provider.max_steps == 3)[0][:64]
    provider.take_counts()
    b = sd.gather_rows(arrays, rows)
    _, n = st.scheduled_sampling_batch(model, arrays, rows, b, provider, 0.0, np.random.default_rng(0), "cpu")
    counts = provider.take_counts()
    assert n == counts["substituted"] == sum(counts[f"substituted_k{k}"] for k in (1, 2, 3)) > 0
    assert all(counts[f"substituted_k{k}"] > 0 for k in (1, 2, 3))
    names = ("history_visit_day_number", "start_day_number", "duration_days", "candidate_is_given", "has_visit_event")
    done = np.array([any(not np.array_equal(b[name][i], arrays[name][r]) for name in names) for i, r in enumerate(rows)])
    assert done.sum() == n and (b["duration_days"][done] > 0).all()
    real = b["history_is_real_visit"][done].astype(bool)
    days = b["history_visit_day_number"][done]
    assert all((np.diff(d[r]) >= 0).all() for d, r in zip(days, real))
    assert (b["start_day_number"][done] == days[:, -1]).all()
    _, n1 = st.scheduled_sampling_batch(model, arrays, rows, sd.gather_rows(arrays, rows), provider, 0.0,
                                        np.random.default_rng(0), "cpu", max_steps=1)
    assert provider.take_counts()["substituted_k2"] == 0


def test_the_replaced_validation_is_fixed_and_chooses_the_checkpoints(synthetic_setup, tmp_path):
    loaded, provider, _, _, _ = synthetic_setup
    arrays = loaded[0]
    eligible = int((provider.is_substitutable & (arrays["split_code"] == 1)).sum())
    rows = st.replaced_valid_rows(arrays, provider, 40, 13)
    assert len(rows) == min(40, eligible) and (rows == st.replaced_valid_rows(arrays, provider, 40, 13)).all()
    assert len(st.replaced_valid_rows(arrays, provider, 10 ** 6, 13)) == eligible
    settings = st.TrainSettings(epochs=3, batch_size=64, max_steps_per_epoch=3, warmup_steps=1, valid_replaced_rows=40, patience=9)
    model = _small_model(loaded)
    provider.take_counts()
    first = st.evaluate_replaced_loss(model, arrays, rows, provider, "cpu", settings)
    second = st.evaluate_replaced_loss(model, arrays, rows, provider, "cpu", settings)
    assert first == second and first[2]["substituted"] > 0  # the same model gives the same loss in every epoch
    c = first[2]  # each row is substituted or refused once
    assert c["substituted"] + sum(v for name, v in c.items() if name.startswith("refused")) == len(rows)
    history = st.train(_small_model(loaded), arrays, settings, tmp_path / "with", "cpu", provider, log=lambda *_: None)
    plain = st.train(_small_model(loaded), arrays, st.TrainSettings(**{**settings.__dict__}), tmp_path / "without", "cpu",
                     log=lambda *_: None)
    log = pd.read_csv(tmp_path / "with" / "train_log.csv")
    assert {"valid_date_loss", "valid_dose_loss", "valid_replaced_date_loss", "valid_replaced_dose_loss",
            "valid_replaced_substituted", "valid_replaced_substituted_k3", "valid_replaced_late_guess"} <= set(log.columns)
    meta = json.loads((tmp_path / "with" / "settings.json").read_text())
    assert meta["checkpoint_loss"] == "replaced_history" and meta["valid_replaced_rows_used"] == len(rows)
    assert meta["valid_replaced_seed"] == 13 and meta["dose_choice"] == "sample"
    assert meta["best_date_epoch"] == int(log.epoch[log.valid_replaced_date_loss.idxmin()])
    assert meta["best_dose_epoch"] == int(log.epoch[log.valid_replaced_dose_loss.idxmin()])
    assert json.loads((tmp_path / "without" / "settings.json").read_text())["checkpoint_loss"] == "true_history"
    # teacher forcing: the training steps are the same with or without the replaced validation
    assert [h["train_date_loss"] for h in history] == [h["train_date_loss"] for h in plain]
    assert [h["valid_date_loss"] for h in history] == [h["valid_date_loss"] for h in plain]
    w_with = torch.load(tmp_path / "with" / "last.pt", weights_only=False)["model"]
    w_plain = torch.load(tmp_path / "without" / "last.pt", weights_only=False)["model"]
    assert all(torch.equal(w_with[k], w_plain[k]) for k in w_with)


def test_a_live_run_with_several_steps_stopped_and_resumed_gives_the_run_without_a_stop(synthetic_setup, tmp_path):
    loaded, provider, _, _, _ = synthetic_setup
    arrays = loaded[0]
    settings = st.TrainSettings(epochs=3, batch_size=64, max_steps_per_epoch=3, warmup_steps=1, scheduled_sampling="live",
                                epsilon_k=0.001, valid_replaced_rows=40, patience=9)
    straight = st.train(_small_model(loaded), arrays, settings, tmp_path / "a", "cpu", provider, log=lambda *_: None)
    part = st.train(_small_model(loaded), arrays, settings, tmp_path / "b", "cpu", provider, log=lambda *_: None, stop_after_epoch=2)
    assert len(part) == 2 and not st.load_checkpoint(tmp_path / "b" / "last.pt")["finished"]
    resumed = st.train(_small_model(loaded), arrays, settings, tmp_path / "b", "cpu", provider, log=lambda *_: None, resume=True)
    assert len(resumed) == 3 and sum(h["train_substituted"] for h in resumed) > 0
    assert sum(h["train_substituted_k2"] + h["train_substituted_k3"] for h in resumed) > 0
    for a, b in zip(straight, resumed):
        for key in ("train_date_loss", "train_dose_loss", "valid_date_loss", "valid_replaced_date_loss", "rows_replaced",
                    "train_substituted_k1", "train_late_guess"):
            assert a[key] == b[key], key
    wa, wb = (st.load_checkpoint(tmp_path / x / "last.pt")["model"] for x in ("a", "b"))
    assert all(torch.equal(wa[n], wb[n]) for n in wa)


def test_the_train_script_runs_live_with_the_numeric_pack_next_to_the_shards(synthetic_setup, tmp_path):
    folder = synthetic_setup[4]
    cmd = [sys.executable, "scripts/survformer_train.py", "--shards-dir", str(folder), "--device", "cpu", "--epochs", "1",
           "--max-steps", "2", "--size", "small", "--run-dir", str(tmp_path / "r"), "--no-predict", "--origin", "2025-10-31",
           "--scheduled-sampling", "live", "--epsilon-k", "0.001"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    # two epochs, stopped after the first and resumed: the trial of a cluster job that reaches its time limit
    two = [c if c != "1" else "2" for c in cmd]
    two[two.index("--run-dir") + 1] = str(tmp_path / "r2")
    r = subprocess.run(two + ["--stop-after-epoch", "1"], capture_output=True, text=True)
    assert r.returncode == 0 and "stopped after epoch 1" in r.stdout, r.stderr[-800:]
    r = subprocess.run(two + ["--resume"], capture_output=True, text=True)
    assert r.returncode == 0 and "resumed from last.pt after epoch 1" in r.stdout, r.stderr[-800:]
    assert len(pd.read_csv(tmp_path / "r2" / "train_log.csv")) == 2
    missing = subprocess.run(cmd + ["--numeric-dir", str(tmp_path / "absent")], capture_output=True, text=True)
    assert missing.returncode != 0 and "numeric pack" in (missing.stderr + missing.stdout)


# ---------------------------------------------------------------------------------------------
# The 50,000-customer pilot (real data, on this computer only)
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pilot_setup():
    if not all(p.exists() for p in PILOT.values()):
        pytest.skip("the 50,000-customer pilot files are not on this computer")
    loaded = sd.load_shards(PILOT["shards"])
    provider = ss.load_provider(PILOT["numeric"], loaded[0], loaded[1], loaded[2])
    return loaded, provider


def test_the_provider_equals_the_mac_encoder_on_the_pilot(pilot_setup):
    loaded, provider = pilot_setup
    arrays, manifest, vocab, _ = loaded
    rows = np.random.default_rng(5).choice(np.where(provider.is_substitutable)[0], size=300, replace=False)
    previous = arrays["previous_spell_row"][rows]
    rm = pd.read_parquet(PILOT["map"], columns=["row_index", "spell_id", "customer_id"])
    rm = rm[rm.row_index.isin(set(previous.tolist()))]
    spells = _read(PILOT["spells"], set(rm.customer_id))[["spell_id", "start_date"]]
    anchors = rm.merge(spells, on="spell_id").rename(columns={"start_date": "step_date"})
    customers = set(anchors.customer_id)
    regimen = _read(PROCESSED / "regimen.parquet")
    tables = {"customer": _read(PROCESSED / "customer.parquet", customers),
              "dose_history": _read(PROCESSED / "dose_history.parquet", customers), "regimen": regimen}
    states = _anchor_states(tables, anchors[["customer_id", "step_date", "row_index"]])
    compared, cells, differences, notes = _compare_rows(provider, arrays, vocab, ps.SequenceConfig(**manifest["config"]),
                                                        regimen, states, rows, np.random.default_rng(6))
    print(f"\npilot: {compared} rows, {cells} cells, {len(differences)} differences, {notes}, counts {provider.counts}")
    assert compared >= 250 and not differences, differences[:5]
    assert notes["history_of_previous_row_differs"] == 0


def test_a_short_live_run_on_the_pilot_shards(pilot_setup, tmp_path):
    loaded, provider = pilot_setup
    history = _live_run(loaded, provider, tmp_path / "run")
    print(f"\npilot live run: replaced {[h['rows_replaced'] for h in history]}, seconds sampling {[h['seconds_sampling'] for h in history]}")
    assert sum(h["rows_replaced"] for h in history) > 0
    assert all(np.isfinite(h["train_date_loss"]) and np.isfinite(h["train_dose_loss"]) for h in history)


def test_time_per_substitution_on_the_pilot(pilot_setup):
    loaded, provider = pilot_setup
    arrays = loaded[0]
    rng = np.random.default_rng(8)
    rows = rng.choice(np.where(provider.is_substitutable)[0], size=2000, replace=False)
    done, t0 = 0, time.perf_counter()
    for row in rows:
        previous = int(arrays["previous_spell_row"][row])
        slots = np.where(arrays["candidate_is_real_slot"][previous])[0][:2]
        done += provider.substitute(int(row), 1, slots) is not None
    per = (time.perf_counter() - t0) / len(rows) * 1000
    print(f"\ntime per substitution: {per:.3f} ms over {len(rows)} calls ({done} substituted)")
    assert done > 0.9 * len(rows) and per < 20
