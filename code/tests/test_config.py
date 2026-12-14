import pandas as pd

from schedpred import config


def test_split_dates_consistent():
    assert config.TRAIN_END == config.FORECAST_ORIGIN
    assert config.FIRST_FORECAST_DAY == config.TEST_START == pd.Timestamp("2025-11-01")
    assert config.TEST_END == config.SAMPLE_END == config.DATA_END


def test_age_bins_are_16_and_increasing():
    edges = config.AGE_BIN_EDGES_MONTHS
    assert len(edges) == 16 and list(edges) == sorted(set(edges))


def test_cohorts_tile_the_calendar():
    years = config.YEAR_COHORTS
    assert years[0][1] == config.ACTIVE_WINDOW[0] == config.SAMPLE_START
    for (_, _, end), (_, start, _) in zip(years, years[1:]):
        assert start == end + pd.Timedelta(days=1)
    assert years[-1][2] == config.SAMPLE_END
    assert config.ACTIVE_WINDOW[1] == config.FORECAST_ORIGIN
    assert len(config.COHORT_LABELS) == 5


def test_known_at_uses_end_of_origin_day():
    o = config.FORECAST_ORIGIN
    assert config.known_at(pd.Timestamp("2025-10-31 23:59"), o)
    assert not config.known_at(pd.Timestamp("2025-11-01 00:00"), o)


def test_data_folders_sit_next_to_code_outside_the_repository():
    """Data lives in <research project>/data, one level above the code/ repository."""
    assert config.PROJECT_ROOT.name == "code"
    assert config.DATA_DIR == config.PROJECT_ROOT.parent / "data"
    assert config.RAW_DIR == config.DATA_DIR / "raw"
    assert config.SYNTHETIC_DIR == config.DATA_DIR / "synthetic"
    assert config.PROCESSED_DIR == config.DATA_DIR / "processed"
    assert config.SCHEMA_DIR == config.DATA_DIR / "schema"
    assert not hasattr(config, "INTERIM_DIR")
    assert config.PROJECT_ROOT not in config.DATA_DIR.parents
