import json

import numpy as np
import pytest

from schedpred import survformer_data as sd


def _arrays(n=7, L=3, K=4):
    a = {"row_index": np.arange(n), "first_row_of_spell": np.arange(n), "candidate_chunk": np.zeros(n, np.int8),
         "previous_spell_row": -np.ones(n, np.int64), "anonymous_customer_key": np.arange(n, dtype=np.int64),
         "split_code": np.array([0, 0, 1, 2, 2, 0, 1], np.int8)[:n]}
    for name in sd.ARRAY_NAMES:
        if name in a:
            continue
        shape = (n,)
        if name.startswith("history_"):
            shape = (n, L, 2) if name in ("history_disease_tokens", "history_product_tokens") else (n, L)
        if name.startswith("candidate_"):
            shape = (n, K)
        a[name] = np.zeros(shape, bool if name in ("history_is_real_visit", "candidate_is_real_slot") else np.int16)
    return a


def test_round_trip_and_row_parts(tmp_path):
    a = _arrays()
    files = sd.save_shards(tmp_path / "s", a, {"x": 1}, {"diseases": ["Flu"]}, np.zeros((5, 7)), shard_rows=3)
    assert len(files) == 3
    b, manifest, vocab, cal = sd.load_shards(tmp_path / "s")
    assert manifest["n_rows"] == 7 and manifest["n_shards"] == 3 and vocab["diseases"] == ["Flu"] and cal.shape == (5, 7)
    assert all(np.array_equal(a[k], b[k]) for k in sd.ARRAY_NAMES)
    parts = sd.split_rows(b)
    assert parts["train"].tolist() == [0, 1, 5] and parts["valid"].tolist() == [2, 6] and parts["test"].tolist() == [3, 4]
    batch = sd.make_batch(b, np.array([0, 3]), "cpu")
    assert batch["history_is_real_visit"].dtype.is_floating_point is False and "row_index" not in batch and batch["duration_days"].shape == (2,)


def test_missing_array_and_wrong_row_index_are_refused(tmp_path):
    a = _arrays()
    bad = {k: v for k, v in a.items() if k != "duration_days"}
    with pytest.raises(ValueError):
        sd.save_shards(tmp_path / "x", bad, {}, {}, np.zeros((1, 7)))
    a["row_index"] = np.arange(7)[::-1].copy()
    sd.save_shards(tmp_path / "y", a, {}, {}, np.zeros((1, 7)))
    with pytest.raises(ValueError):
        sd.load_shards(tmp_path / "y")


def test_forbidden_names_are_found_without_printing_them(tmp_path):
    folder = tmp_path / "s"
    sd.save_shards(folder, _arrays(), {"a": "x"}, {"diseases": ["Flu", "TT Example Center"]}, np.zeros((1, 7)))
    hits = sd.forbidden_hits(folder, ["Forbidden Word", "Example Center", "Other Place"])
    assert hits == ["name #1"]  # only the center name in the vocabulary; the text of the name itself is not returned
    (folder / "Forbidden Word note.txt").write_text("x")
    assert "name #0" in sd.forbidden_hits(folder, ["Forbidden Word", "Example Center"])


def test_the_shard_folder_has_no_identifier_files(tmp_path):
    sd.save_shards(tmp_path / "s", _arrays(), {}, {}, np.zeros((1, 7)))
    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == ["calendar_daily.npz", "manifest.json", "shard_000.npz", "vocab.json"]
    json.loads((tmp_path / "s" / "manifest.json").read_text())


def test_a_shard_folder_in_another_format_is_refused(tmp_path):
    sd.save_shards(tmp_path / "s", _arrays(), {}, {}, np.zeros((1, 7)))
    assert json.loads((tmp_path / "s" / "manifest.json").read_text())["format"] == "survformer_shards_v2"
    manifest = json.loads((tmp_path / "s" / "manifest.json").read_text())
    manifest["format"] = "survformer_shards_v1"  # the old names and the old candidates
    (tmp_path / "s" / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="rebuild it"):
        sd.load_shards(tmp_path / "s")
    with pytest.raises(ValueError, match="rebuild it"):
        sd.load_manifest_vocab_calendar(tmp_path / "s")


def test_identifier_problems_finds_extra_arrays_text_and_id_keys(tmp_path):
    sd.save_shards(tmp_path / "ok", _arrays(), {"stats": {"customers_with_history_cut": 0.1}}, {"diseases": ["Flu"]}, np.zeros((1, 7)))
    assert sd.identifier_problems(tmp_path / "ok") == []
    bad = tmp_path / "bad"
    sd.save_shards(bad, _arrays(), {"customer_id": "x"}, {}, np.zeros((1, 7)))
    z = dict(np.load(bad / "shard_000.npz"))
    z["customer_id"] = np.array(["K1"] * 7)
    z["sex"] = np.array(["F"] * 7)
    np.savez(bad / "shard_000.npz", **z)
    (bad / "note.txt").write_text("x")
    problems = " | ".join(sd.identifier_problems(bad))
    assert "unexpected array customer_id" in problems and "array sex" in problems and "unexpected file note.txt" in problems
    assert "key customer_id in manifest.json" in problems
