from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from schedpred import due_dates as dd
from schedpred import preprocess_inputs as pi
from schedpred import survformer_data as sd
from schedpred import survformer_sequence as ps
from schedpred.hazard_inputs import hazard_is_validation_customer

T = pd.Timestamp
ORIGIN, TRAIN_START, DATA_END = T("2025-10-31"), T("2023-11-01"), T("2026-10-31")
DISEASES = ["A", "B", "C", "D", "E"]


def _candidates(spell_ids, n_candidates, wait_end=None):
    """One candidate per disease (clause 3.4) for each spell; disease A is a series in progress, due in 30 days, given at the next visit."""
    rows = []
    for sid in spell_ids:
        for k in range(n_candidates):
            rows.append({"spell_id": sid, "candidate_id": f"{sid.split('#')[0]}#{DISEASES[k]}", "disease": DISEASES[k],
                         "regimen_id": 10 + k, "dose_no": 2 if k == 0 else 1, "product_id": 1 + k,
                         "candidate_kind": "series_in_progress" if k == 0 else "new_disease", "has_open_planned_dose": int(k == 1),
                         "open_planned_dose_age_days": 12 if k == 1 else pd.NA, "due_date": pd.NaT,
                         "days_until_due_date": 30 if k == 0 else pd.NA, "is_given_at_next_visit": 1 if k == 0 else 0,
                         "is_interval_missing": False, "reference_dose_id": "x", "is_completed_regimen": k == 2,
                         "n_doses_received": 3 if k == 2 else 0, "days_since_last_dose": 200 if k == 2 else pd.NA,
                         "is_within_launched_age_range": True, "is_older_than_every_max_age": False,
                         "has_waiting_time_regimen": k == 2, "waiting_time_end_date": wait_end if k == 2 else pd.NaT})
    return pd.DataFrame(rows)


def _tables(n_candidates=3):
    """A tiny part 3. Customer K1: provider visits 2025-01-01, 02-01, 06-01 and 08-01, an outside visit on 2025-03-01 that
    entered the system only on 2025-07-15, and a visit on 2025-11-15 (after the origin). Customer K2: one training spell."""
    visits = pd.DataFrame({
        "customer_id": ["K1"] * 6 + ["K2"] * 2,
        "visit_date": [T(x) for x in ("2025-01-01", "2025-02-01", "2025-03-01", "2025-06-01", "2025-08-01", "2025-11-15",
                                      "2024-01-01", "2024-03-01")],
        "source": ["provider", "provider", "external", "provider", "provider", "provider", "provider", "provider"],
        "vaccine_ids": [[1], [1, 2], [2], [2], [3], [2], [1], [1]],
        "diseases": [["A"], ["A", "B"], ["B"], ["B"], ["C"], ["B"], ["A"], ["A"]], "n_doses": [1, 2, 1, 1, 1, 1, 1, 1],
        "days_since_previous_visit": [np.nan, 31, 28, 92, 61, 106, np.nan, 60],
        "entered_in_system_date": [T(x) for x in ("2025-01-01", "2025-02-01", "2025-07-15", "2025-06-01", "2025-08-01",
                                                  "2025-11-15", "2024-01-01", "2024-03-01")],
        "is_entered_before_origin": [True, True, True, True, True, False, True, True], "visit_index": [1, 2, 3, 4, 5, 6, 1, 2]})
    ids = ["K1#20250201#train", "K1#20250601#train", "K1#20250801#train", "K1#20250801#test", "K2#20240101#train"]
    spells = pd.DataFrame({
        "customer_id": ["K1", "K1", "K1", "K1", "K2"], "spell_id": ids,
        "start_date": [T("2025-02-01"), T("2025-06-01"), T("2025-08-01"), T("2025-08-01"), T("2024-01-01")],
        "end_date": [T("2025-06-01"), T("2025-08-01"), T("2025-10-31"), T("2025-11-15"), T("2024-03-01")],
        "duration_days": [120, 61, 91, 106, 60], "event": [1, 1, 0, 1, 1],
        "split": ["train", "train", "train", "test", "train"], "days_waited_at_origin": [pd.NA, pd.NA, pd.NA, 91, pd.NA],
        "days_before_training_start": [0, 0, 0, 0, 0], "sample_weight": [2.0] * 5})
    customer = pd.DataFrame({"customer_id": ["K1", "K2"], "birth_date": [T("2024-12-01"), T("2023-12-01")], "sex": ["F", "M"],
                             "first_package_date": [T("2025-05-01"), pd.NaT], "first_single_date": [T("2025-01-01"), T("2024-01-01")]})
    vd = pd.DataFrame({"vaccine_id": [1, 2], "disease": ["A", "B"], "n_doses": [5, 5]})
    return visits, spells, _candidates(ids, n_candidates, T("2027-01-01")), customer, vd


def _build(**cfg):
    v, s, c, cu, vd = _tables(cfg.pop("n_candidates", 3))
    return ps.build_sequences(v, s, c, cu, vd, ORIGIN, TRAIN_START, ps.SequenceConfig(**cfg))


def _row(d, spell_id):
    return np.where(d.row_map.spell_id.to_numpy() == spell_id)[0][0]


def _day(text):
    return (T(text) - ps.EPOCH_DAY).days


def test_gap_token_examples():
    t = ps.gap_token([np.nan, 1, 36, 730, 800])
    assert t[0] == 1 and t[1] == 2 and t[2] == 8 and t[3] == 16 and t[4] == 17
    assert t.max() < ps.N_GAP_TOKENS


def test_customer_type_is_at_the_cut_date_not_for_life():
    # K1 bought a single dose on 2025-01-01 and a package on 2025-05-01: single at the spell start 2025-02-01, hybrid on 2025-06-01
    d = _build(max_visits=8)
    a = d.arrays
    assert a["customer_type_at_start"][_row(d, "K1#20250201#train")] == ps.TYPE_CODES["single"]
    assert a["customer_type_at_start"][_row(d, "K1#20250601#train")] == ps.TYPE_CODES["hybrid"]
    assert a["customer_type_at_start"][_row(d, "K2#20240101#train")] == ps.TYPE_CODES["single"]  # single on 2024-01-01, same day as the start


def test_history_is_left_padded_and_ends_at_the_spell_start():
    d = _build(max_visits=4)
    a = d.arrays
    row = _row(d, "K1#20250601#train")
    # in the system on 2025-06-01: 01-01, 02-01 and 06-01 (the outside visit of 03-01 entered on 07-15)
    assert a["history_is_real_visit"][row].tolist() == [False, True, True, True]
    assert a["visit_count"][row] == 3
    assert a["history_gap_token"][row, 1] == 1 and a["history_gap_token"][row, 2] == ps.gap_token([31])[0]
    assert a["history_gap_token"][row, 3] == ps.gap_token([120])[0]  # 02-01 to 06-01: the visit of 03-01 is not known yet
    assert a["history_visit_day_number"][row, -1] == a["start_day_number"][row] == _day("2025-06-01")


def test_a_visit_entered_after_the_spell_start_enters_only_later_histories():
    d = _build(max_visits=8)
    a, outside = d.arrays, _day("2025-03-01")
    early, late = _row(d, "K1#20250601#train"), _row(d, "K1#20250801#train")
    assert not (a["history_visit_day_number"][early][a["history_is_real_visit"][early]] == outside).any()
    days = a["history_visit_day_number"][late][a["history_is_real_visit"][late]]
    assert days.tolist() == [_day(x) for x in ("2025-01-01", "2025-02-01", "2025-03-01", "2025-06-01", "2025-08-01")]  # by visit date
    gaps = a["history_gap_token"][late][a["history_is_real_visit"][late]]
    assert gaps.tolist() == [1] + [int(ps.gap_token([g])[0]) for g in (31, 28, 92, 61)]
    assert a["visit_count"][late] == 5 and a["visit_count"][early] == 3


def test_a_visit_after_the_origin_never_enters_a_history():
    d = _build(max_visits=8)
    assert not (d.arrays["history_visit_day_number"][d.arrays["history_is_real_visit"]] == _day("2025-11-15")).any()
    assert d.stats["spells_with_history_window_too_short"] == 0


def test_gap_of_the_first_visit_of_a_cut_window_is_the_gap_to_the_visit_before_it():
    # 30 monthly visits, a window of 4: the first visit of the window has a gap of 28 to 31 days, not "first visit"
    days = pd.date_range("2023-01-01", periods=30, freq="MS")
    visits = pd.DataFrame({"customer_id": "K3", "visit_date": days, "source": "provider", "vaccine_ids": [[1]] * 30,
                           "diseases": [["A"]] * 30, "n_doses": 1, "days_since_previous_visit": np.nan,
                           "entered_in_system_date": days, "is_entered_before_origin": True, "visit_index": range(1, 31)})
    sid = "K3#20250601#test"
    spells = pd.DataFrame({"customer_id": ["K3"], "spell_id": [sid], "start_date": [days[-1]], "end_date": [T("2026-01-01")],
                           "duration_days": [214], "event": [1], "split": ["test"], "days_waited_at_origin": [152],
                           "days_before_training_start": [0], "sample_weight": [1.0]})
    customer = pd.DataFrame({"customer_id": ["K3"], "birth_date": [T("2020-01-01")], "sex": ["F"],
                             "first_package_date": [pd.NaT], "first_single_date": [pd.NaT]})
    cfg = ps.SequenceConfig(max_visits=4)
    d = ps.build_sequences(visits, spells, _candidates([sid], 3), customer, pd.DataFrame(), ORIGIN, TRAIN_START, cfg)
    a = d.arrays
    assert a["visit_count"][0] == 30 and a["history_is_real_visit"][0].all()
    assert (a["history_gap_token"][0] > 1).all()  # no "first visit" token inside the window
    # the same customer through the prediction path
    cand = _candidates([sid], 3).drop(columns=["spell_id", "is_given_at_next_visit"])
    state = dd.CustomerState("K3", T("2025-10-31"), T("2020-01-01"), {"sex": "F", "customer_type_at_step_date": "none"}, visits,
                             days[-1], 152, cand)
    enc = ps.encode_states([state], d.vocab, cfg)
    for name in ("history_visit_day_number", "history_gap_token", "history_source_code", "history_is_real_visit",
                 "history_disease_tokens", "history_product_tokens", "visit_count", "start_day_number", "age_days"):
        assert np.array_equal(enc[name][0], a[name][0]), name


def test_customer_type_feature_uses_the_start_date():
    d = _build(max_visits=8)
    a = d.arrays
    r_early = _row(d, "K1#20250201#train")  # before the package: single only
    r_late = _row(d, "K1#20250601#train")  # after the package: hybrid
    assert a["customer_type_at_start"][r_early] == 2 and a["customer_type_at_start"][r_late] == 3
    assert (a["history_customer_type"][r_early][a["history_is_real_visit"][r_early]] == 2).all()
    # a test spell takes the type at the origin (the cut date of the test chain), not at its start
    v, s_, c, cu, vd = _tables()
    cu.loc[cu.customer_id == "K1", "first_package_date"] = T("2025-09-15")  # bought after the test spell started (2025-08-01), before the origin
    t = ps.build_sequences(v, s_, c, cu, vd, ORIGIN, TRAIN_START, ps.SequenceConfig(max_visits=8))
    assert t.arrays["customer_type_at_start"][_row(t, "K1#20250801#test")] == 3  # hybrid at the origin
    assert t.arrays["customer_type_at_start"][_row(t, "K1#20250801#train")] == 2  # a training spell: at its own start


def test_one_candidate_per_disease_with_its_features():
    d = _build(n_candidates=4)
    a = d.arrays
    row = _row(d, "K1#20250601#train")
    real = a["candidate_is_real_slot"][row]
    assert real.sum() == 4 and (a["candidate_chunk"] == 0).all()
    tokens = a["candidate_disease_token"][row][real]
    assert (np.diff(tokens) > 0).all()  # one slot per disease, in a fixed order
    by_disease = {d.vocab.diseases[t - 2]: i for i, t in zip(np.flatnonzero(real), tokens)}
    s = lambda name, disease: a[name][row, by_disease[disease]]
    assert s("candidate_kind_code", "A") == 1 and s("candidate_kind_code", "B") == 2
    assert s("candidate_days_until_due_date", "A") == 30 and s("candidate_has_no_due_date", "A") == 0
    assert s("candidate_has_no_due_date", "B") == 1
    assert s("candidate_has_open_planned_dose", "B") == 1 and s("candidate_open_planned_dose_age_days", "B") == 12
    assert s("candidate_open_planned_dose_age_days", "A") == -1  # no open planned dose: -1, never a made-up number
    assert s("candidate_is_completed_regimen", "C") == 1 and s("candidate_n_doses_received", "C") == 3
    assert s("candidate_days_since_last_dose", "C") == 200
    assert s("candidate_days_until_waiting_end", "C") == _day("2027-01-01") - _day("2025-06-01")  # counted from the spell start
    assert s("candidate_has_waiting_end_date", "C") == 1 and s("candidate_has_waiting_end_date", "A") == 0
    assert s("candidate_is_given", "A") == 1 and a["candidate_is_given"][row].sum() == 1
    assert s("candidate_product_token", "A") >= 2 and s("candidate_regimen_token", "A") >= 2


def test_test_rows_keep_every_candidate_in_extra_rows_and_train_rows_are_cut():
    d = _build(max_candidates=2, n_candidates=5)
    split, chunk = d.arrays["split_code"], d.arrays["candidate_chunk"]
    assert d.stats["extra_test_rows"] == 2  # 5 diseases in 2 slots: chunks 0, 1, 2 -> two extra rows
    assert (chunk[split != 2] == 0).all() and chunk[split == 2].max() == 2
    assert d.arrays["candidate_is_real_slot"][split == 2].sum() == 5
    assert d.arrays["candidate_is_real_slot"][split != 2].sum(1).max() == 2 and d.stats["train_spells_with_candidates_cut"] == 4


def test_validation_customers_follow_the_hazard_model_hash():
    d = _build()
    rm = d.row_map
    train_like = rm[rm.split_code < 2]
    expected = hazard_is_validation_customer(train_like.customer_id, 0.15, 0)
    assert ((train_like.split_code.to_numpy() == 1) == expected).all()
    assert (rm[rm.split_code == 2].split_code == 2).all()  # test rows are never validation rows


def test_vocabulary_is_fitted_on_the_training_part_only():
    v, s, c, cu, vd = _tables()
    v.loc[v.customer_id == "K2", "diseases"] = [["Z"], ["Z"]]
    voc = ps.build_vocabularies(v, c, ["K1"], ["K1#20250201#train"])
    assert "Z" not in voc.diseases and voc.disease_token("Z") == 1
    assert voc.disease_token("A") >= 2
    assert voc.product_token(pd.NA) == 0 and voc.regimen_token(pd.NA) == 0


def test_arrays_hold_no_identifiers_and_row_order_is_shuffled():
    d = _build()
    a = d.arrays
    assert set(a) == set(sd.ARRAY_NAMES)
    assert not {"customer_id", "sample_weight", "birth_date", "province_name", "strata_id", "household_id"} & set(a)
    codes = pd.Series(a["anonymous_customer_key"]).groupby(d.row_map.customer_id.to_numpy()).nunique()
    assert (codes == 1).all() and a["anonymous_customer_key"].min() >= 0  # one anonymous key per customer
    for x in a.values():
        assert x.dtype != object
    assert np.array_equal(a["row_index"], np.arange(len(a["row_index"])))
    assert set(d.row_map.columns) >= {"row_index", "customer_id", "spell_id", "split_code", "age_group"}
    assert "candidate_ids" not in d.row_map.columns  # the join script rebuilds them from customer_id and the disease token


def test_manifest_has_the_shard_format_and_the_history_filter():
    d = _build()
    m = ps.manifest_of(d, ORIGIN, TRAIN_START)
    assert m["format"] == sd.SHARD_FORMAT == "survformer_shards_v2" and "entered_in_system_date" in m["stats"]["history_filter"]
    assert "pos_weight" not in m


@pytest.fixture(scope="module")
def synthetic_part3(synthetic):
    return pi.build_all(synthetic, ORIGIN, TRAIN_START, DATA_END)


def test_synthetic_part3_gives_consistent_arrays(synthetic, synthetic_part3):
    p = synthetic_part3
    d = ps.build_sequences(p["visits"], p["spells"], p["candidates"], synthetic["customer"], p["vaccine_disease"], ORIGIN,
                           TRAIN_START)
    a = d.arrays
    assert len(a["row_index"]) >= len(p["spells"])
    assert (a["duration_days"] >= 1).all() and (a["days_before_training_start"] >= 0).all()
    assert (a["candidate_is_given"][a["split_code"] == 2] == 0).all()  # no label on test rows
    # the previous spell ended exactly where this one starts
    rows = np.where(a["previous_spell_row"] >= 0)[0]
    prev = a["previous_spell_row"][rows]
    assert (a["start_day_number"][prev] + a["duration_days"][prev] == a["start_day_number"][rows]).all()
    assert (a["has_visit_event"][prev] == 1).all() and (a["split_code"][prev] < 2).all()
    train_rows = rows[a["split_code"][rows] < 2]
    assert (a["split_code"][a["previous_spell_row"][train_rows]] == a["split_code"][train_rows]).all()
    assert a["age_group"].min() >= 0 and a["age_group"].max() < ps.N_AGE_GROUPS
    assert d.stats["spells_with_history_window_too_short"] == 0 and d.stats["train_spells_with_candidates_cut"] == 0


def test_encode_states_gives_the_arrays_of_the_training_path_for_the_same_customer(synthetic, synthetic_part3):
    """Both paths (the table of a test spell and a customer state at the origin) must give the same history and the same
    candidate arrays, with the customer type of the shared customer state (cut date = origin)."""
    p = synthetic_part3
    d = ps.build_sequences(p["visits"], p["spells"], p["candidates"], synthetic["customer"], p["vaccine_disease"], ORIGIN,
                           TRAIN_START)
    states = pi.build_states(synthetic, ORIGIN, TRAIN_START, DATA_END)[:40]
    enc = ps.encode_states(states, d.vocab)
    rm = d.row_map
    same = ["history_visit_day_number", "history_gap_token", "history_source_code", "history_disease_tokens",
            "history_product_tokens", "history_is_real_visit", "visit_count", "start_day_number", "age_days",
            "days_waited_at_origin", "age_group", "sex", "customer_type_at_start", "history_customer_type"] + [n for n, _, _ in ps.CANDIDATE_ARRAYS]
    n_checked = 0
    for pos, st in enumerate(states):
        r_state = np.where((enc["state_pos"] == pos) & (enc["candidate_chunk"] == 0))[0][0]
        r_train = rm.index[(rm.customer_id == st.customer_id) & (rm.split_code == 2) & (rm.candidate_chunk == 0)]
        assert len(r_train) == 1
        for name in same:
            assert np.array_equal(enc[name][r_state], d.arrays[name][r_train[0]]), (name, st.customer_id)
        n_checked += 1
    assert n_checked == 40


def test_the_history_equals_the_visits_of_the_shared_filter_visits_entered_by(synthetic, synthetic_part3):
    """The vectorised filter of build_sequences must keep the visits of preprocess_inputs.visits_entered_by on the start day."""
    p = synthetic_part3
    d = ps.build_sequences(p["visits"], p["spells"], p["candidates"], synthetic["customer"], p["vaccine_disease"], ORIGIN,
                           TRAIN_START)
    visits, spells = p["visits"], p["spells"].set_index("spell_id")
    by_customer = {c: g for c, g in visits.groupby("customer_id")}
    rm, a = d.row_map, d.arrays
    late = {c for c, g in by_customer.items() if (g.entered_in_system_date > g.visit_date).any()}
    rows = rm.index[(rm.candidate_chunk == 0)]
    n_late = 0
    for r in rows:
        sp = spells.loc[rm.spell_id[r]]
        kept = pi.visits_entered_by(by_customer[rm.customer_id[r]], sp.start_date).sort_values("visit_date")
        days = ps.days_since_epoch(kept.visit_date)
        assert a["visit_count"][r] == len(kept)
        mask = a["history_is_real_visit"][r]
        assert np.array_equal(a["history_visit_day_number"][r][mask], days[-mask.sum():] if mask.sum() else days[:0])
        n_late += rm.customer_id[r] in late and len(by_customer[rm.customer_id[r]]) != len(kept)
    assert n_late > 0  # some spell in the sample really leaves out a visit that entered the system later


def _same_data(a, b):
    """Every array, the row map, the vocabulary and the statistics (but the build settings) of two SequenceData are equal."""
    assert set(a.arrays) == set(b.arrays)
    for name in a.arrays:
        assert np.array_equal(a.arrays[name], b.arrays[name]), name
    pd.testing.assert_frame_equal(a.row_map, b.row_map)
    assert a.vocab.to_dict() == b.vocab.to_dict()
    skip = {"customers_per_group", "groups"}
    assert {k: v for k, v in a.stats.items() if k not in skip} == {k: v for k, v in b.stats.items() if k not in skip}


def test_the_step_tracker_does_not_change_the_arrays_and_records_every_step():
    v, s, c, cu, vd = _tables(4)
    plain = ps.build_sequences(v, s, c, cu, vd, ORIGIN, TRAIN_START, ps.SequenceConfig(max_candidates=3))
    tracker = ps.StepMemory(interval=0.05)
    try:
        tracked = ps.build_sequences(v, s, c, cu, vd, ORIGIN, TRAIN_START, ps.SequenceConfig(max_candidates=3), tracker=tracker)
    finally:
        tracker.close()
    _same_data(plain, tracked)
    steps = {x["step"]: x for x in tracker.summary()}
    assert {"read_spells", "vocabulary", "read_block_tables", "block_visits", "block_history", "block_candidate_rows",
            "block_candidate_arrays", "block_links", "join_blocks", "shuffle", "row_map"} <= set(steps)
    assert all(x["peak_memory_mib"] > 10 and x["peak_memory_mib"] >= x["start_memory_mib"] and x["seconds"] >= 0 for x in steps.values())
    assert tracker.peak_memory_mib() >= max(x["peak_memory_mib"] for x in steps.values()) - 1e-6


def test_groups_of_customers_give_exactly_the_arrays_of_a_single_build_on_the_synthetic_data(synthetic, synthetic_part3):
    p = synthetic_part3
    args = (p["visits"], p["spells"], p["candidates"], synthetic["customer"], p["vaccine_disease"], ORIGIN, TRAIN_START)
    single = ps.build_sequences(*args)
    grouped = ps.build_sequences(*args, customers_per_group=7)
    assert grouped.stats["groups"] > 50 and single.stats["groups"] == 1
    _same_data(single, grouped)
    # with a small number of slots the test spells get extra rows: the extra rows of every group still come after all base rows
    cfg = ps.SequenceConfig(max_candidates=8)
    s2, g2 = ps.build_sequences(*args, cfg), ps.build_sequences(*args, cfg, customers_per_group=13)
    assert s2.stats["extra_test_rows"] > 0
    _same_data(s2, g2)


def test_the_parquet_source_with_compact_columns_gives_the_arrays_of_the_frame_source(synthetic, synthetic_part3, tmp_path):
    p = synthetic_part3
    for name in ("visits", "spells", "candidates"):
        p[name].to_parquet(tmp_path / f"{name}.parquet")
    synthetic["customer"].to_parquet(tmp_path / "customer.parquet")
    frame = ps.build_sequences(p["visits"], p["spells"], p["candidates"], synthetic["customer"], p["vaccine_disease"], ORIGIN, TRAIN_START)
    source = ps.ParquetSource(tmp_path, tmp_path)
    for group in (None, 11):
        _same_data(frame, ps.build_sequences_from_source(source, ORIGIN, TRAIN_START, customers_per_group=group))
    kept = set(sorted(set(p["spells"].customer_id))[:30])
    small = ps.build_sequences_from_source(ps.ParquetSource(tmp_path, tmp_path, kept), ORIGIN, TRAIN_START)
    assert set(small.row_map.customer_id) <= kept and len(small.row_map) > 0


def test_candidates_split_into_part_files_give_the_arrays_of_one_candidate_file(synthetic, synthetic_part3, tmp_path):
    p = synthetic_part3
    one, parts = tmp_path / "one", tmp_path / "parts"
    for folder in (one, parts):
        folder.mkdir()
        for name in ("visits", "spells"):
            p[name].to_parquet(folder / f"{name}.parquet")
        synthetic["customer"].to_parquet(folder / "customer.parquet")
    p["candidates"].to_parquet(one / "candidates.parquet")
    # two parts by customer, as the full population is written: every spell of a customer is in one part
    customers = sorted(set(p["spells"].customer_id))
    first_half = set(customers[: len(customers) // 2])
    cand_customer = p["candidates"].spell_id.map(p["spells"].set_index("spell_id").customer_id)
    in_first = cand_customer.isin(first_half).to_numpy()
    p["candidates"][in_first].to_parquet(parts / "candidates_part_000.parquet")
    p["candidates"][~in_first].to_parquet(parts / "candidates_part_001.parquet")
    assert in_first.any() and (~in_first).any()
    source = ps.ParquetSource(parts, parts)
    assert [f.name for f in source.candidate_files()] == ["candidates_part_000.parquet", "candidates_part_001.parquet"]
    for group in (None, 11):
        _same_data(ps.build_sequences_from_source(ps.ParquetSource(one, one), ORIGIN, TRAIN_START, customers_per_group=group),
                   ps.build_sequences_from_source(source, ORIGIN, TRAIN_START, customers_per_group=group))
    p["candidates"].to_parquet(parts / "candidates.parquet")  # both forms at once: the build stops
    with pytest.raises(ValueError, match="both"):
        source.candidate_files()


def test_the_candidate_id_rebuilt_by_the_join_script_equals_the_table(synthetic, synthetic_part3):
    import importlib.util

    spec = importlib.util.spec_from_file_location("survformer_join_script", Path(__file__).resolve().parents[1] / "scripts" / "survformer_join.py")
    join = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(join)
    p = synthetic_part3
    d = ps.build_sequences(p["visits"], p["spells"], p["candidates"], synthetic["customer"], p["vaccine_disease"], ORIGIN, TRAIN_START)
    rows = d.row_map.index[d.row_map.candidate_chunk == 0][:300]
    info = d.row_map.loc[rows].reset_index(drop=True)
    table = join.candidate_table(info, np.zeros((len(rows), 32)), d.arrays["candidate_disease_token"][rows],
                                 d.arrays["candidate_is_real_slot"][rows], d.vocab.diseases)
    expected = p["candidates"][p["candidates"].spell_id.isin(set(info.spell_id))]
    assert len(table) == len(expected)
    assert set(table.candidate_id) == set(expected.candidate_id)
    got = set(zip(table.customer_id, table.disease))
    assert got == set(zip(expected.spell_id.str.split("#").str[0], expected.disease))


def _same_numeric_state(a, b):
    from dataclasses import fields

    for f in fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if f.name == "candidates":
            assert set(x) == set(y)
            for k in x:
                assert np.array_equal(x[k], y[k]), k
        elif isinstance(x, np.ndarray):
            assert np.array_equal(x, y), f.name
        else:
            assert x == y, f.name


def test_the_numeric_pack_gives_back_the_states_and_update_numeric_agrees(synthetic, synthetic_part3, tmp_path):
    from schedpred import due_dates as dd
    from schedpred import due_dates_numeric as dn

    p = synthetic_part3
    tables_n, names = dd.numeric_regimen_tables(synthetic["regimen"], ORIGIN)
    sp = p["spells"][p["spells"].split == "train"].head(60)
    anchors = pd.DataFrame({"customer_id": sp.customer_id.to_numpy(), "step_date": sp.start_date.to_numpy(), "row_index": np.arange(len(sp)) * 3})
    tables = {k: synthetic[k] for k in ("customer", "dose_history", "regimen")}
    states, rows = ps.numeric_states_of_anchors(tables, anchors, ORIGIN, DATA_END, tables_n, names)
    assert len(states) == len(rows) > 20 and rows == sorted(rows)
    pack = sd.pack_numeric_states(states, np.array(rows), len(names))
    assert pack["dose_offset"][-1] == len(pack["dose_regimen"]) and pack["row_index"].dtype == np.int64
    sd.save_numeric_pack(tmp_path / "numeric", pack, tables_n, names, "2025-10-31")
    assert sd.identifier_problems(tmp_path / "numeric") == []
    loaded, tables_back, meta = sd.load_numeric_pack(tmp_path / "numeric")
    assert meta["disease_names"] == names and meta["n_states"] == len(states)
    checked = 0
    for i, state in enumerate(states):
        back = sd.unpack_numeric_state(loaded, i, tables_back)
        _same_numeric_state(back, state)
        slots = np.flatnonzero(state.candidates["is_candidate"])[:2]
        visit_day = state.step_day + 10
        _same_numeric_state(dn.update_numeric(tables_back, back, visit_day, slots), dn.update_numeric(tables_n, state, visit_day, slots))
        checked += 1
    assert checked == len(states)
