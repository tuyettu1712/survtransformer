import numpy as np
import pandas as pd
import pytest

from schedpred import evaluation_bootstrap as eb


def test_indices_stay_inside_strata_and_repeat_with_the_seed():
    strata = np.array(["a", "a", "a", "b", "b"])
    first = list(eb.bootstrap_indices(strata, 5, seed=1))
    again = list(eb.bootstrap_indices(strata, 5, seed=1))
    for x, y in zip(first, again):
        assert (x == y).all() and len(x) == 5
        assert set(x[:3]) <= {0, 1, 2} and set(x[3:]) <= {3, 4}


def test_paired_bootstrap_shares_resamples_between_models():
    rng = np.random.default_rng(0)
    values = rng.normal(size=200)
    fns = {"a": lambda idx: values[idx].mean(), "b": lambda idx: values[idx].mean() + 0.5}
    out = eb.paired_bootstrap(fns, np.repeat(["s1", "s2"], 100), n_resamples=50, seed=3)
    diff = out[out.kind.str.startswith("difference")].iloc[0]
    # the same resamples are used, so the difference is exactly 0.5 in every draw
    assert diff.estimate == pytest.approx(0.5) and diff.ci_low == pytest.approx(0.5) and diff.ci_high == pytest.approx(0.5)
    model_a = out[(out.name == "a") & (out.kind == "model")].iloc[0]
    assert model_a.ci_low < model_a.estimate < model_a.ci_high


def test_metrics_by_group_small_groups_are_flagged():
    groups = pd.Series(["x", "x", "x", "y", None])
    out = eb.metrics_by_group(lambda idx: float(len(idx)), groups, min_size=2)
    assert out.set_index("group").loc["x", "value"] == 3
    assert out.set_index("group").loc["y", "note"] == "not enough customers"
    assert "unknown" in set(out.group)


def test_reliable_horizon_stops_at_first_failure():
    assert eb.reliable_horizon({3: 0.82, 6: 0.74, 9: 0.69, 12: 0.75}) == 6
    assert eb.reliable_horizon({3: 0.5}) is None
