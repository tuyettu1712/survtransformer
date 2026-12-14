import warnings

import pandas as pd
import pytest

from schedpred import io, schema, synth


@pytest.fixture(scope="module", params=["parquet", "csv.gz"])
def written(request, tmp_path_factory, synthetic):
    out = tmp_path_factory.mktemp(request.param.replace(".", "_"))
    synth.write(synthetic, out, request.param)
    return out


def test_round_trip(written, synthetic):
    """B_2 written as the data provider delivers it comes back with the spec columns and values."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", io.DataWarning)
        tables = io.load_all(written)
    # The only thing lost: status_updated_at is not delivered (data_spec delivery notes).
    assert [str(w.message) for w in caught] == [
        "dose_history: optional column(s) not delivered, added empty: ['status_updated_at']"]
    for name, table in schema.TABLES.items():
        got, want = tables[name], synthetic[name]
        assert list(got.columns) == table.column_names
        assert [str(t) for t in got.dtypes] == [c.dtype for c in table.columns]
        if name == "dose_history":
            assert got.status_updated_at.isna().all()
            got, want = got.drop(columns="status_updated_at"), want.drop(columns="status_updated_at")
        pd.testing.assert_frame_equal(got, want, check_dtype=False, check_exact=False, check_like=False)
    assert any("is_external" in n for n in tables["dose_history"].attrs["adapted"])


def test_adapt_delivered_dose_history(synthetic):
    raw = synth.as_delivered(synthetic["dose_history"])
    out, notes = io.adapt_dose_history(raw, synthetic["center"], synthetic["regimen"])
    assert (out.source.to_numpy() == synthetic["dose_history"].source.to_numpy()).all()
    assert (out.recorded_at == out.schedule_created_at).all()
    assert out.internal_region.notna().all() and out.max_age_days.notna().all()
    assert len(notes) == 5


def test_status_may_be_missing_for_now(synthetic):
    raw = synth.as_delivered(synthetic["dose_history"]).drop(columns=["status"])
    df, _ = io.adapt_dose_history(raw, synthetic["center"], synthetic["regimen"])
    with pytest.warns(io.DataWarning, match="not delivered yet.*status"):
        out = io.validate_and_cast(df, schema.DOSE_HISTORY, allow_missing=("status",))
    assert out.status.isna().all()


def test_without_center_table_regions_are_missing(synthetic):
    raw = synth.as_delivered(synthetic["dose_history"])
    df, _ = io.adapt_dose_history(raw, None, synthetic["regimen"])
    with pytest.raises(io.SchemaError, match="internal_region"):
        io.validate_and_cast(df, schema.DOSE_HISTORY, allow_missing=("status",))


def test_min_max_interval_columns_are_accepted_quietly(synthetic):
    df = synthetic["dose_history"].assign(min_interval_days=28, max_interval_days=60)
    with warnings.catch_warnings():
        warnings.simplefilter("error", io.DataWarning)
        out = io.validate_and_cast(df, schema.DOSE_HISTORY)
    assert "min_interval_days" in out


def test_missing_required_column_fails(synthetic):
    df = synthetic["dose_history"].drop(columns=["completed_on", "patient_regimen_id"])
    with pytest.raises(io.SchemaError, match="completed_on.*patient_regimen_id"):
        io.validate_and_cast(df, schema.DOSE_HISTORY)


def test_missing_optional_column_warns_and_adds_empty(synthetic):
    df = synthetic["dose_history"].drop(columns=["sms_sent_at", "expected_date"])
    with pytest.warns(io.DataWarning, match="optional"):
        out = io.validate_and_cast(df, schema.DOSE_HISTORY)
    assert out.sms_sent_at.isna().all() and out.attrs["missing_optional"] == ["expected_date", "sms_sent_at"]


def test_csv_text_values_are_cast(tmp_path):
    df = pd.DataFrame({
        "week_start": ["2026-02-16"], "iso_year": ["2026"], "iso_week": ["8"], "month": ["2"],
        "tet_date": ["2026-02-17"], "weeks_to_tet": ["0"], "tet_days_in_week": ["5"],
        "holiday_days_in_week": ["0"], "extra_col": ["x"],
    })
    df.to_csv(tmp_path / "B_3_LichTuan_NgayLe.csv.gz", index=False)
    with pytest.warns(io.DataWarning):
        out = io.load_table("calendar_week", tmp_path)
    assert out.week_start.iloc[0] == pd.Timestamp("2026-02-16")
    assert out.weeks_to_tet.dtype == "Int64" and "extra_col" in out


def test_bad_values_warn(tmp_path):
    df = pd.DataFrame({"strata_id": ["a"], "cohort": ["2023_24"], "age_bin": ["2-3m"],
                       "internal_region": ["g"], "customer_type": ["single"], "N_h": ["ten"],
                       "pct_population": ["1"], "n_h": ["1"], "pct_sample": ["1"], "weight": ["1.5"]})
    with pytest.warns(io.DataWarning, match="N_h"):
        out = io.validate_and_cast(df, schema.SAMPLE_ALLOCATION)
    assert out.N_h.isna().all()


def test_split_files_are_concatenated(tmp_path, synthetic):
    d = synthetic["dose_history"]
    half = len(d) // 2
    d.iloc[:half].to_parquet(tmp_path / "B_2_LichSuTiem_part1.parquet", index=False)
    d.iloc[half:].to_parquet(tmp_path / "B_2_LichSuTiem_part2.parquet", index=False)
    assert len(io.load_table("dose_history", tmp_path)) == len(d)


def test_missing_core_table_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.load_all(tmp_path)


def test_load_geography_round_trip(written, synthetic):
    out = io.load_geography(written)
    assert set(out) == {"geography_customer", "geography_dose"}
    assert len(out["geography_customer"]) == len(synthetic["customer"])
    assert len(out["geography_dose"]) == len(synthetic["dose_history"])


def test_load_geography_rejects_wrong_columns_and_duplicate_keys(tmp_path, synthetic):
    synth.write(synthetic, tmp_path, "parquet")
    bad = pd.read_parquet(tmp_path / "geography_dose.parquet").drop(columns="geography_source")
    bad.to_parquet(tmp_path / "geography_dose.parquet", index=False)
    with pytest.raises(io.SchemaError, match="columns"):
        io.load_geography(tmp_path)
    synth.write(synthetic, tmp_path, "parquet")
    dup = pd.read_parquet(tmp_path / "geography_customer.parquet")
    pd.concat([dup, dup.iloc[:1]]).to_parquet(tmp_path / "geography_customer.parquet", index=False)
    with pytest.raises(io.SchemaError, match="not unique"):
        io.load_geography(tmp_path)


def test_load_geography_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.load_geography(tmp_path)
