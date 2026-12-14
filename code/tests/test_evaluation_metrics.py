import numpy as np
import pytest

from schedpred import evaluation_metrics as em


def test_cumulative_probability_constant_hazard_and_rules():
    h = np.full((3, 731), 0.01)
    prob, clamped, beyond = em.cumulative_probability(h, np.array([10, 700, 731]), 30)
    assert prob[0] == pytest.approx(1 - 0.99 ** 30) and not clamped[0]
    assert not clamped[1] and prob[1] == pytest.approx(1 - 0.99 ** 30)  # 700 + 30 = 730 is the last resolved day
    assert beyond[2] and np.isnan(prob[2])


def test_cumulative_probability_clamps_after_day_730():
    h = np.full((1, 731), 0.01)
    prob, clamped, _ = em.cumulative_probability(h, np.array([720]), 30)
    assert clamped[0] and prob[0] == pytest.approx(1 - 0.99 ** 10)  # only days 721..730 count


def test_cumulative_probability_grid_matches_scalar():
    h = np.full((2, 731), 0.02)
    grid, _, _ = em.cumulative_probability(h, np.array([0, 5]), np.array([30, 90]))
    one, _, _ = em.cumulative_probability(h, np.array([0, 5]), 90)
    assert grid[:, 1] == pytest.approx(one)


def test_auc_hand_example():
    score = [0.8, 0.6, 0.7, 0.3, 0.2]
    case = [1, 1, 0, 0, 0]
    assert em.time_dependent_auc(score, case, [not c for c in case]) == pytest.approx(5 / 6)


def test_auc_ties_weights_and_empty():
    assert em.time_dependent_auc([1, 1], [True, False], [False, True]) == pytest.approx(0.5)
    # a heavy control that outranks the case lowers the weighted AUC
    assert em.time_dependent_auc([0.5, 0.9, 0.1], [1, 0, 0], [0, 1, 1], weight=[1, 3, 1]) == pytest.approx(0.25)  # 1 of 4 weighted control units is below the case
    assert np.isnan(em.time_dependent_auc([0.5], [True], [False]))


def test_censoring_survival_admin_only_is_one_and_early_censoring_drops():
    t = np.array([365, 365, 100, 200])
    assert (em.censoring_survival(t, [0, 0, 1, 1]) == 1).all()
    g = em.censoring_survival(np.array([50, 365, 365, 365]), [0, 1, 1, 1])
    assert g[49] == 1 and g[50] == pytest.approx(0.75) and g[365] == pytest.approx(0.75)
    assert em.censoring_survival(np.array([1, 1]), [0, 0]).min() == pytest.approx(0.05)


def test_brier_without_censoring():
    g = np.ones(366)
    # visit on day 40 predicted 0.7, no visit predicted 0.2: (0.09 + 0.04) / 2
    assert em.brier_ipcw([0.7, 0.2], [40, 365], [1, 0], g, 90) == pytest.approx(0.065)


def test_brier_inverse_weight():
    g = np.ones(366)
    g[90:] = 0.8
    # the customer without a visit after day 90 has weight 1 / 0.8
    assert em.brier_ipcw([0.7, 0.2], [40, 365], [1, 0], g, 90) == pytest.approx((0.09 + 0.04 / 0.8) / 2)


def test_integrated_brier_constant_score():
    g = np.ones(366)
    grid = np.array([10, 20, 30])
    prob = np.full((2, 3), 0.0)
    # nobody visits: p = 0 and no visit, score 0 on every day
    assert em.integrated_brier(prob, grid, [365, 365], [0, 0], g) == pytest.approx(0.0)


def test_chain_step_errors_censored_main_number():
    out = em.chain_step_errors([45, 400, np.nan], [38, np.nan, 100])
    assert out["n_without_prediction"] == 1
    # customer 1: |45 - 38| = 7; customer 2: min(400, 365) vs no visit (365) = 0; customer 3: no prediction counts as 365: |365 - 100| = 265
    assert out["mae_censored"] == pytest.approx((7 + 0 + 265) / 3)
    assert out["mae_observed"] == pytest.approx((7 + 265) / 2)
    assert out["share_true_censored"] == pytest.approx(1 / 3)
    assert out["share_pred_inside_when_censored"] == pytest.approx(0.0)


def test_chain_step_errors_use_the_same_customers_for_every_model():
    true = [10, 20, 30]
    a = em.chain_step_errors([10, 20, np.nan], true)
    b = em.chain_step_errors([10, 20, 30], true)
    assert a["n_customers"] == b["n_customers"] == 3 and a["mae_censored"] > b["mae_censored"] == 0


def test_precision_recall_exact_match():
    out = em.precision_recall_f1([{"flu", "hep"}, {"flu"}], [{"flu"}, {"flu"}])
    assert out["micro_precision"] == pytest.approx(2 / 3) and out["micro_recall"] == pytest.approx(1.0)
    assert em.exact_set_match([{"flu", "hep"}, {"flu"}], [{"flu"}, {"flu"}]) == pytest.approx(0.5)


def test_macro_averages_labels():
    out = em.precision_recall_f1([{"a"}, {"b"}], [{"a"}, {"c"}])
    # label a: p = r = 1; label b: p = 0, r undefined (0); label c: r = 0, p undefined (0)
    assert out["micro_f1"] == pytest.approx(0.5)
    assert out["macro_f1"] == pytest.approx(1 / 3) and out["macro_precision"] == pytest.approx(1 / 3)


def test_wape_hand_example():
    assert em.wape([100, 120, 80], [90, 130, 100]) == pytest.approx(40 / 300)


def test_top_n_precision_recall():
    out = em.top_n_precision_recall([0.9, 0.8, 0.1, 0.2], [1, 0, 1, 0], 0.5)
    assert out == {"n_called": 2, "precision": 0.5, "recall": 0.5}


def test_median_visit_day():
    h = np.full((3, 731), 0.1)
    h[2] = 0.0
    out = em.median_visit_day(h, np.array([0, 5, 0]))
    assert out[0] == 7 and out[1] == 7 and np.isnan(out[2])


def test_cell_731_does_not_change_auc_or_brier():
    rng = np.random.default_rng(1)
    base = rng.uniform(0, 0.02, size=(40, 731))
    other = base.copy()
    base[:, 730], other[:, 730] = 1.0, 0.5
    d0 = rng.integers(0, 300, size=40)
    for t in (30, 90, 365):
        p1, _, _ = em.cumulative_probability(base, d0, t)
        p2, _, _ = em.cumulative_probability(other, d0, t)
        assert (p1 == p2).all()
    np.testing.assert_array_equal(em.median_visit_day(base, d0), em.median_visit_day(other, d0))


# --- disease-level metrics -----------------------------------------------------------------------------

def test_pr_auc_roc_auc_log_loss_and_weights():
    assert em.average_precision([0.9, 0.8, 0.1], [1, 0, 1]) == pytest.approx(5 / 6)
    assert np.isnan(em.average_precision([0.5, 0.4], [0, 0]))
    assert em.roc_auc([0.9, 0.2], [1, 0]) == 1.0 and np.isnan(em.roc_auc([0.9, 0.2], [1, 1]))
    assert em.log_loss([0.9, 0.2], [1, 0]) == pytest.approx((-np.log(0.9) - np.log(0.8)) / 2)
    assert em.log_loss([0.9, 0.2], [1, 0], [3, 1]) == pytest.approx((-3 * np.log(0.9) - np.log(0.8)) / 4)


def test_calibration_table_and_error():
    table, ece = em.calibration_table([0.25] * 10, [1, 1] + [0] * 8)
    assert len(table) == 1 and table.n.iloc[0] == 10 and table.observed_rate.iloc[0] == pytest.approx(0.2)
    assert ece == pytest.approx(0.05)  # the model says 0.25, the real rate is 0.2


def test_curve_points_are_cut_to_the_maximum_number_of_points():
    rng = np.random.default_rng(0)
    score, label = rng.random(5000), rng.integers(0, 2, 5000)
    roc, pr = em.curve_points(score, label, kind="roc", max_points=50), em.curve_points(score, label, kind="pr", max_points=50)
    assert len(roc) <= 50 and len(pr) <= 50 and list(roc.columns) == ["fpr", "tpr", "threshold"]


def test_concordance_index_orders_and_censoring():
    assert em.concordance_index([0.9, 0.5, 0.1], [10, 20, 30], [1, 1, 1]) == 1.0
    assert em.concordance_index([0.1, 0.5, 0.9], [10, 20, 30], [1, 1, 1]) == 0.0
    assert em.concordance_index([0.5, 0.5], [10, 20], [1, 1]) == 0.5  # equal risks count half
    assert em.concordance_index([0.9, 0.1], [10, 20], [0, 0]) != em.concordance_index([0.9, 0.1], [10, 20], [0, 0])  # NaN: no pair
    # a customer without a visit (censored) is only the later one of a pair
    assert em.concordance_index([0.9, 0.1], [20, 10], [0, 1]) == 0.0


def test_set_scores_are_the_same_in_every_python_process():
    # The order of a set of strings changes with PYTHONHASHSEED; the scores must not change with it,
    # even in the last digit, so that the output files of two runs are byte-identical.
    import os
    import subprocess
    import sys

    code = (
        "from schedpred import evaluation_metrics as em\n"
        "labels = [f'disease {k}' for k in range(40)]\n"
        "pred = [set(labels[k % 7:k % 7 + 9]) for k in range(300)]\n"
        "true = [set(labels[k % 5:k % 5 + 12]) for k in range(300)]\n"
        "weight = [0.1 + k / 7 for k in range(300)]\n"
        "print(repr(sorted(em.precision_recall_f1(pred, true, weight).items())))\n"
    )
    outputs = set()
    for seed in ("1", "2", "3", "4"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        outputs.add(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                                   text=True, check=True).stdout)
    assert len(outputs) == 1
