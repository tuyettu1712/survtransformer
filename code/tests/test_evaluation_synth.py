import numpy as np
import pytest

from schedpred import evaluation_synth as es


def test_truth_has_columns_and_is_reproducible():
    a, b = es.synthetic_truth(200, seed=3), es.synthetic_truth(200, seed=3)
    assert list(a.columns) == list(es.TRUTH_COLUMNS)
    assert a.equals(b) and a.customer_id.is_unique
    assert 0.3 < a.visit_day_1.notna().mean() < 0.9
    assert (a.visit_day_2.dropna() >= a.visit_day_1[a.visit_day_2.notna()]).all()


def test_oracle_puts_all_hazard_on_the_true_day():
    truth = es.synthetic_truth(100, seed=1)
    pred = es.synthetic_prediction(truth, "oracle")
    visited = truth.visit_day_1.notna().to_numpy()
    assert pred.hazards[~visited].sum() == 0
    day = (truth.days_waited_at_origin + truth.visit_day_1)[visited].astype(int).clip(upper=730).to_numpy()
    assert (pred.hazards[visited, day - 1] == 1.0).all()


def test_random_has_equal_hazards_and_bad_quality_is_rejected():
    pred = es.synthetic_prediction(es.synthetic_truth(50, seed=2), "random")
    assert np.all(pred.hazards == 0.003)
    with pytest.raises(ValueError):
        es.synthetic_prediction(es.synthetic_truth(5), "perfect")
