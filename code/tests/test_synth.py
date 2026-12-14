import pandas as pd
import pytest

from schedpred import config, geography, schema, synth


def test_tables_follow_schema(synthetic):
    for name, table in schema.TABLES.items():
        df = synthetic[name]
        assert list(df.columns) == table.column_names, name
        for col in table.columns:
            assert str(df[col.name].dtype) == col.dtype, (name, col.name)


def test_seeded_and_reproducible():
    p = synth.SynthParams(n_population=300, n_sample=100, n_min_group=5)
    a, b = synth.generate(p), synth.generate(p)
    for name in schema.TABLES:
        pd.testing.assert_frame_equal(a[name], b[name])


def test_weights_scale_sample_to_population(synthetic):
    cust, alloc = synthetic["customer"], synthetic["sample_allocation"]
    pop = synthetic["_population_strata"]
    assert cust.sample_weight.sum() == pytest.approx(alloc.N_h.sum())
    assert alloc.N_h.sum() == len(pop)
    assert len(cust) == alloc.n_h.sum()


def test_realistic_features_present(synthetic):
    d = synthetic["dose_history"]
    assert d.dose_no.max() >= 3  # multi-dose regimens
    assert {"open", "external", "completed"} <= set(d.status.dropna())
    assert set(synthetic["sample_allocation"].customer_type) == set(config.CUSTOMER_TYPES[:3])
    assert set(synthetic["sample_allocation"].cohort) == set(config.COHORT_LABELS)
    # Some regimen instance switched product mid-series.
    given = d[(d.source == "internal") & d.completed_on.notna()]
    assert (given.groupby("patient_regimen_id").vaccine_id.nunique() > 1).any()
    # Yearly flu: a customer with several flu instances.
    flu = d[(d.regimen_id == 108) & (d.dose_no == 1)]
    assert (flu.groupby("customer_id").patient_regimen_id.nunique() > 1).any()
    # Every row has a product and diseases (data_spec B_2), and a price source.
    assert d.vaccine_id.notna().all() and d.disease_list.notna().all()
    assert set(d.price_source) == set(config.PRICE_SOURCES)


def test_external_doses_entered_at_a_provider_visit(synthetic):
    """8c / 8k: entered later than given, on a day the customer came to the provider."""
    d = synthetic["dose_history"]
    ext = d[d.source == "external"]
    assert len(ext) and (ext.schedule_created_at.dt.normalize() > ext.completed_on).all()
    visits = set(zip(d.loc[(d.source == "internal") & d.completed_on.notna(), "customer_id"],
                     d.loc[(d.source == "internal") & d.completed_on.notna(), "completed_on"]))
    assert all((c, t) in visits for c, t in zip(ext.customer_id, ext.schedule_created_at.dt.normalize()))


def test_returning_customers_silent_in_active_window(synthetic):
    d = synthetic["dose_history"]
    alloc = synthetic["sample_allocation"]
    cust = synthetic["customer"]
    returning = cust[cust.strata_id.str.startswith("returning|")].customer_id
    assert len(returning)
    r = d[d.customer_id.isin(returning) & (d.source == "internal")]
    lo, hi = config.ACTIVE_WINDOW
    assert not r.completed_on.between(lo, hi).any()
    assert not r.schedule_created_at.dt.normalize().between(lo, hi).any()
    assert alloc.loc[alloc.cohort == "returning", "N_h"].sum() > 0


def test_dose_timing_follows_regimen_interval(synthetic):
    """Gap to the next dose = interval_days of the previous dose + a delay that is rarely negative."""
    d = synthetic["dose_history"]
    given = d[d.completed_on.notna()].sort_values(["patient_regimen_id", "dose_no"])
    prev_gap = given.groupby("patient_regimen_id").recommended_interval_days.shift()
    gap = (given.completed_on - given.groupby("patient_regimen_id").completed_on.shift()).dt.days
    has = prev_gap.notna() & gap.notna()
    delay = gap[has] - prev_gap[has]
    assert (delay >= -7).all()
    assert 0 < delay.median() < 30 and (delay > 60).mean() > 0.02


def test_b2_rules_match_b4(synthetic):
    d, reg = synthetic["dose_history"], synthetic["regimen"].set_index(["regimen_id", "dose_no"])
    idx = pd.MultiIndex.from_frame(d[["regimen_id", "dose_no"]])
    assert idx.isin(reg.index).all()
    assert (d.max_age_days.to_numpy() == reg.max_age_days.reindex(idx).to_numpy()).all()
    assert synthetic["regimen"].regimen_last_use_date.notna().any()  # a retired regimen is in the reference


def test_payment_type_and_injection_center(synthetic):
    d = synthetic["dose_history"]
    ext = d.source == "external"
    assert d.loc[~ext, "payment_type"].notna().all() and d.loc[ext, "payment_type"].isna().all()
    assert d.loc[ext, "injection_center_id"].isna().all()
    given = ~ext & d.completed_on.notna()
    assert d.loc[given, "injection_center_id"].notna().all()
    moved = given & (d.injection_center_id != d.center_id)
    assert 0 < moved.mean() < 0.2
    # Package doses are matched to the injection invoice too, but move centers rarely (8l).
    pkg = given & (d.payment_type == "package")
    assert 0 < moved[pkg].mean() < moved[given & (d.payment_type == "single")].mean()
    assert d.loc[moved, "price_source"].ne("none").all()  # unmatched doses keep the regimen center
    # Regions follow the injection center (8l).
    region = d.injection_center_id.fillna(d.center_id).map(synthetic["center"].set_index("center_id").internal_region)
    assert (region.astype("string") == d.internal_region).all()


def test_promotions_pull_regimen_starts(synthetic):
    d = synthetic["dose_history"]
    starts = d[(d.source == "internal") & (d.dose_no == 1) & d.completed_on.notna() & (d.regimen_id != 108)]
    promo_share = starts.completed_on.map(synth.in_promo).mean()
    weeks = pd.date_range("2022-01-03", "2026-10-26", freq="W-MON")
    base_share = sum(w in set(synth.PROMO_WEEKS) for w in weeks) / len(weeks)
    assert promo_share > 1.15 * base_share


def test_weekly_doses_count_refunds_and_discounts(synthetic):
    w = synthetic["weekly_doses"]
    assert (w.doses_discounted <= w.doses).all() and w.doses_discounted.sum() > 0
    assert (w.discount_total <= w.list_price_total).all()


def test_tet_dip_in_weekly_volume(synthetic):
    w = synthetic["weekly_doses"].groupby("week_start").doses.sum()
    cal = synthetic["calendar_week"].set_index("week_start")
    w = w[w.index >= "2023-01-01"]
    offset = cal.weeks_to_tet.reindex(w.index)
    tet_week = w[offset == 0].mean()
    normal = w[offset.abs().between(8, 20)].mean()
    assert tet_week < 0.6 * normal


def test_calendar_examples(synthetic):
    cal = synthetic["calendar_week"].set_index("week_start")
    assert cal.loc["2025-12-08", "weeks_to_tet"] == -10
    assert cal.loc["2026-02-16", "weeks_to_tet"] == 0
    assert cal.loc["2026-02-16", "tet_days_in_week"] > 0
    assert cal.index.min() == pd.Timestamp("2021-01-04")


def test_write_never_writes_population(tmp_path, synthetic):
    paths = synth.write(synthetic, tmp_path, "parquet")
    names = [*schema.TABLES, "geography_customer", "geography_dose"]  # the two geography files sit beside the tables
    assert sorted(p.name for p in paths) == sorted(f"{n}.parquet" for n in names)


def test_dose_history_written_as_delivered(tmp_path, synthetic):
    synth.write(synthetic, tmp_path, "parquet")
    cols = set(pd.read_parquet(tmp_path / "dose_history.parquet").columns)
    assert {"is_external", "dose_center_id"} <= cols
    assert "injection_center_id" in cols
    assert not cols & {"source", "center_id", "recorded_at", "internal_region", "max_age_days"}


def test_geography_files(synthetic, tmp_path):
    gc, gd = synthetic["geography_customer"], synthetic["geography_dose"]
    assert list(gc.columns) == list(geography.GEOGRAPHY_CUSTOMER_COLUMNS)
    assert list(gd.columns) == list(geography.GEOGRAPHY_DOSE_COLUMNS)
    assert gc.customer_id.is_unique and gd.dose_id.is_unique
    assert set(gc.customer_id) == set(synthetic["customer"].customer_id)
    assert set(gd.dose_id) == set(synthetic["dose_history"].dose_id)
    assert gc.notna().all().all()  # made-up provinces always map
    assert set(gd.geography_source.dropna()) <= {"injection", "dose_center"}
    assert set(gc.home_geography_region) <= set(synth.GEO_REGIONS)
    # The delivered tables carry no geography_region column.
    for name in schema.TABLES:
        assert not any("geography" in c for c in synthetic[name].columns), name
    paths = synth.write(synthetic, tmp_path, "parquet")
    assert {p.name for p in paths} >= {"geography_customer.parquet", "geography_dose.parquet"}


def test_geography_follows_the_center(synthetic):
    d, c = synthetic["dose_history"], synthetic["center"].set_index("center_id").center_province
    g = synthetic["geography_dose"].set_index("dose_id")
    injected = d[d.injection_center_id.notna()].set_index("dose_id")
    assert (g.loc[injected.index, "dose_province_new"] == injected.injection_center_id.map(c)).all()


def test_processed_tables_follow_the_contract(synthetic):
    import pandas as pd
    from schedpred import config, preprocess_inputs as pi, schema
    out = synth.processed_tables(synthetic, config.FORECAST_ORIGIN, config.TRAIN_START, config.DATA_END)
    for name, table in schema.CONTRACT_TABLES.items():
        pending = [c for c in pi.PENDING_IN_SCHEMA.get(name, ()) if c not in table.column_names]
        assert schema.validate_frame(out[name].drop(columns=pending), table) == [], name
    d = out["dose_history"]
    assert not d.price_filled.any() and not d.is_interval_missing.isna().any()
    assert (out["spells"].split == "test").any() and out["candidates"].is_given_at_next_visit.sum() > 0
