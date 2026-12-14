"""schema.py must match data/schema/data_spec.md (outside the repository) exactly (tables, columns, order, level, type)."""

import re

import pytest

from schedpred import config, schema

SPEC = config.SCHEMA_DIR / "data_spec.md"
LEVELS = {"Bắt buộc": True, "Nên có": False}

# The schema folder is outside the repository and never committed, so a fresh clone has no spec to compare against.
pytestmark = pytest.mark.skipif(not SPEC.exists(), reason=f"{SPEC} not present")


def parse_spec() -> dict[str, list[tuple[str, bool, str]]]:
    """Return {code_name: [(column, required, type), ...]} from the markdown tables."""
    tables: dict[str, list[tuple[str, bool, str]]] = {}
    current = None
    for line in SPEC.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## B_\w+ → `(\w+)`", line)
        if m:
            current = m.group(1)
            tables[current] = []
            continue
        if line.startswith("## "):
            current = None
            continue
        if current and line.startswith("| ") and not line.startswith("| Column"):
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
            if cells[1] in LEVELS:
                tables[current].append((cells[0], LEVELS[cells[1]], cells[2]))
    return tables


SPEC_TABLES = parse_spec() if SPEC.exists() else {}
# Columns renamed after the delivered spec (data contract clause 6.3): the spec file keeps the old name.
RENAMED_AFTER_SPEC = {"customer": {"weight": "sample_weight"},
                      "dose_history": {"interval_missing": "is_interval_missing", "interval_is_same_day": "is_next_dose_same_day"},
                      "regimen": {"interval_missing": "is_interval_missing", "interval_is_same_day": "is_next_dose_same_day"}}
COLUMNS_AFTER_SPEC = {"regimen": ("launch_date", "regimen_first_use_date", "regimen_last_use_date")}
DROPPED_AFTER_SPEC = {"regimen": ("is_active",)}  # the flag was replaced by the first and last use dates  # added after the delivered spec (the launch plan)
for _table, _names in RENAMED_AFTER_SPEC.items():
    if _table in SPEC_TABLES:
        SPEC_TABLES[_table] = [(_names.get(n, n), r, t) for n, r, t in SPEC_TABLES[_table] if n not in DROPPED_AFTER_SPEC.get(_table, ())]


def test_same_tables():
    assert set(SPEC_TABLES) == set(schema.TABLES) - set(schema.NOT_IN_SPEC)


@pytest.mark.parametrize("name", sorted(set(schema.TABLES) - set(schema.NOT_IN_SPEC)))
def test_columns_match_spec(name):
    ours = [(c.name, c.required, c.spec_type) for c in schema.TABLES[name].columns
            if c.name not in COLUMNS_AFTER_SPEC.get(name, ())]
    assert ours == SPEC_TABLES[name]


def test_every_type_has_a_dtype():
    for t in schema.TABLES.values():
        for c in t.columns:
            assert c.dtype


def test_non_nullable_columns_are_required():
    for t in schema.TABLES.values():
        for c in t.columns:
            if not c.nullable:
                assert c.required, (t.name, c.name)


def test_derived_dose_history_columns_are_spec_columns():
    names = schema.DOSE_HISTORY.column_names
    assert all(c in names for c in schema.DOSE_HISTORY_DERIVED)
    assert all(new in names for new in schema.DOSE_HISTORY_RENAMES.values())
    assert not any(c in names for c in schema.DOSE_HISTORY_TOLERATED)


def test_undated_fields_exist_in_dose_history():
    names = schema.DOSE_HISTORY.column_names
    assert all(f in names for f in schema.UNDATED_MUTABLE_FIELDS)


# ---------------------------------------------------------------------------------------------
# The data contract (docs/data_contract.md, Appendix A)
# ---------------------------------------------------------------------------------------------
import numpy as np
import pandas as pd

CONTRACT = config.RESEARCH_PROJECT_ROOT / "docs" / "data_contract.md"
needs_contract = pytest.mark.skipif(not CONTRACT.exists(), reason=f"{CONTRACT} not present")
APPENDIX_TYPES = {"string": "STRING", "date": "DATE", "integer": "INT", "float": "FLOAT", "numeric": "NUMERIC",
                  "timestamp": "TIMESTAMP", "boolean": "BOOL", "0 or 1": "INT (0/1)",
                  "list of integers": "LIST_INT", "list of strings": "LIST_STRING"}
APPENDIX_SECTIONS = {"A.2": "customer", "A.3": "dose_history", "A.4": "regimen", "A.5": "center",
                     "A.6": "calendar_week", "A.7": "weekly_doses", "A.8": "vaccine_disease", "A.9": "visits",
                     "A.10": "spells", "A.11": "candidates"}


def parse_appendix() -> dict[str, list[tuple]]:
    """Return {table: [(field, spec_type, required_or_None), ...]} from the tables of Appendix A."""
    out, current = {}, None
    for line in CONTRACT.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^### (A\.\d+) ", line)
        if m:
            current = APPENDIX_SECTIONS.get(m.group(1))
            if current:
                out[current] = []
            continue
        if line.startswith("#"):
            current = None
        if current and line.startswith("| ") and not line.startswith("| Field") and not line.startswith("| ---"):
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
            if "," in cells[0] or cells[1] == "flags":  # the one row that lists the flag columns together
                continue
            required = {"yes": True, "no": False}.get(cells[2]) if len(cells) == 4 and cells[2] in ("yes", "no") else None
            out[current].append((cells[0], APPENDIX_TYPES[cells[1]], required))
    return out


def extra_columns(name):
    return set(schema.EXTRA_BEYOND_APPENDIX.get(name, ())) | ({"price_filled", "price_fill_basis", "vaccine_id_missing",
                                                                "is_interval_missing"} if name == "dose_history" else set())


@needs_contract
@pytest.mark.parametrize("name", sorted(APPENDIX_SECTIONS.values()))
def test_contract_tables_match_appendix(name):
    appendix = parse_appendix()[name]
    table = schema.CONTRACT_TABLES[name]
    ours = [c for c in table.columns if c.name not in extra_columns(name)]
    assert [(c.name, c.spec_type) for c in ours] == [(f, t) for f, t, _ in appendix]
    if name in schema.PART2_TABLES:
        assert [c.required for c in ours] == [r for _, _, r in appendix]


@needs_contract
def test_flag_columns_of_the_contract_exist():
    names = schema.CONTRACT_DOSE_HISTORY.column_names
    for flag in ("price_filled", "price_fill_basis", "vaccine_id_missing", "is_interval_missing",
                 "price_fill_n", "is_next_dose_same_day"):
        assert flag in names


def test_part_numbers_and_table_names():
    assert set(schema.PART2_TABLES) == {"customer", "dose_history", "regimen", "center", "calendar_week", "weekly_doses"}
    assert set(schema.PART3_TABLES) == {"vaccine_disease", "visits", "spells", "candidates"}
    assert all(t.part == 2 for t in schema.PART2_TABLES.values())
    assert all(t.part == 3 for t in schema.PART3_TABLES.values())
    assert all(t.key for t in schema.CONTRACT_TABLES.values())


def test_delivered_tables_are_not_changed_by_the_contract():
    assert "price_filled" not in schema.DOSE_HISTORY.column_names
    assert schema.TABLES["dose_history"] is schema.DOSE_HISTORY


def tiny_spells(**changes) -> pd.DataFrame:
    df = pd.DataFrame({
        "customer_id": ["a", "a"], "spell_id": ["s1", "s1"],
        "start_date": pd.to_datetime(["2025-09-01", "2025-09-01"]),
        "end_date": pd.to_datetime(["2025-10-31", "2025-12-10"]),
        "duration_days": pd.array([60, 100], dtype="Int64"), "event": pd.array([0, 1], dtype="Int8"),
        "split": ["train", "test"], "days_waited_at_origin": pd.array([pd.NA, 60], dtype="Int64"), "days_before_training_start": [0, 0],
        "sample_weight": [14.38, 14.38]})
    for k, v in changes.items():
        df[k] = v
    return df


def test_validate_accepts_a_correct_frame():
    assert schema.validate_frame(tiny_spells(), schema.SPELLS) == []
    schema.check_frame(tiny_spells(), schema.SPELLS)


@pytest.mark.parametrize("changes, text", [
    ({"event": pd.array([0, 2], dtype="Int8")}, "event"),
    ({"duration_days": pd.array([60, 732], dtype="Int64")}, "above the maximum"),
    ({"split": ["train", "val"]}, "split"),
    ({"sample_weight": [14.38, None]}, "may not be empty"),
    ({"start_date": ["2025-09-01", "2025-09-01"]}, "expected dates"),
    ({"split": ["train", "train"]}, "duplicate"),
])
def test_validate_rejects_a_wrong_frame(changes, text):
    problems = schema.validate_frame(tiny_spells(**changes), schema.SPELLS)
    assert problems and any(text in p for p in problems), problems
    with pytest.raises(schema.ContractError):
        schema.check_frame(tiny_spells(**changes), schema.SPELLS)


def test_validate_reports_missing_and_extra_columns():
    problems = schema.validate_frame(tiny_spells().drop(columns="sample_weight").assign(other=1), schema.SPELLS)
    assert any("missing columns ['sample_weight']" in p for p in problems)
    assert any("not in the contract ['other']" in p for p in problems)


def test_validate_list_columns_and_nullable_dates():
    visits = pd.DataFrame({
        "customer_id": ["a", "a"], "visit_date": pd.to_datetime(["2025-01-10", "2025-03-02"]),
        "visit_index": [1, 2], "source": ["provider", "external"],
        "vaccine_ids": [[1, 2], [3]], "diseases": [["Flu"], ["Hep B", "Polio"]], "n_doses": [2, 1],
        "days_since_previous_visit": pd.array([pd.NA, 51], dtype="Int64"), "entered_in_system_date": pd.to_datetime(["2025-01-10", "2025-03-05"]),
        "is_entered_before_origin": [True, True]})
    assert schema.validate_frame(visits, schema.VISITS) == []
    bad = visits.assign(vaccine_ids=[["x"], [3]])
    assert any("list of integers" in p for p in schema.validate_frame(bad, schema.VISITS))


def test_candidates_may_have_an_empty_due_date_and_carry_interval_missing():
    c = pd.DataFrame({
        "spell_id": ["s1"], "candidate_id": ["c1"], "disease": ["Cholera"], "regimen_id": [185], "dose_no": [3],
        "product_id": pd.array([pd.NA], dtype="Int64"), "candidate_kind": ["series_in_progress"], "has_open_planned_dose": [0], "due_date": pd.to_datetime([None]),
        "days_until_due_date": pd.array([pd.NA], dtype="Int64"), "is_given_at_next_visit": pd.array([pd.NA], dtype="Int8"),
        "is_interval_missing": [True], "reference_dose_id": ["p1#3"],
        "open_planned_dose_age_days": pd.array([pd.NA], dtype="Int64"), "is_completed_regimen": [False], "n_doses_received": [2],
        "days_since_last_dose": pd.array([30], dtype="Int64"), "is_within_launched_age_range": [True],
        "is_older_than_every_max_age": [False], "has_waiting_time_regimen": [False],
        "waiting_time_end_date": pd.to_datetime([None])})
    assert schema.validate_frame(c, schema.CANDIDATES) == []
