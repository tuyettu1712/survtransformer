import numpy as np
import pytest
import torch

from schedpred import survformer as sf


def _cfg(**kw):
    return sf.SurvFormerConfig(d_model=16, n_layers=2, n_heads=2, d_ff=32, dropout=0.0, n_diseases=6, n_products=5,
                               n_regimens=5, n_gap_tokens=18, **kw)


def _batch(B=4, L=5, K=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda hi, *shape: torch.randint(1, hi, shape, generator=g)
    flag = lambda *shape: torch.randint(0, 2, shape, generator=g)
    mask = torch.zeros(B, L, dtype=torch.bool)
    mask[:, -3:] = True
    return {
        "history_is_real_visit": mask, "history_visit_day_number": r(2000, B, L), "history_gap_token": r(18, B, L),
        "history_source_code": r(3, B, L), "history_customer_type": r(4, B, L), "history_disease_tokens": r(6, B, L, 4),
        "history_product_tokens": r(5, B, L, 3), "age_days": r(2000, B), "start_day_number": r(3000, B) + 2000,
        "sex": r(3, B), "visit_count": torch.full((B,), 8), "duration_days": r(300, B),
        "has_visit_event": torch.ones(B, dtype=torch.long), "days_before_training_start": torch.zeros(B, dtype=torch.long),
        "days_waited_at_origin": torch.zeros(B, dtype=torch.long),
        "candidate_disease_token": r(6, B, K), "candidate_regimen_token": r(5, B, K), "candidate_product_token": r(5, B, K),
        "candidate_dose_number": r(4, B, K), "candidate_kind_code": r(4, B, K), "candidate_has_open_planned_dose": flag(B, K),
        "candidate_open_planned_dose_age_days": r(60, B, K) - 1, "candidate_days_until_due_date": r(400, B, K) - 200,
        "candidate_has_no_due_date": flag(B, K), "candidate_n_doses_received": r(5, B, K) - 1,
        "candidate_days_since_last_dose": r(300, B, K) - 1, "candidate_is_completed_regimen": flag(B, K),
        "candidate_is_within_launched_age_range": flag(B, K), "candidate_is_older_than_every_max_age": flag(B, K),
        "candidate_has_waiting_time_regimen": flag(B, K), "candidate_days_until_waiting_end": r(4000, B, K) - 100,
        "candidate_has_waiting_end_date": flag(B, K), "candidate_is_given": flag(B, K),
        "candidate_is_real_slot": torch.ones(B, K, dtype=torch.bool),
    }


def _model(**kw):
    torch.manual_seed(0)
    return sf.SurvFormer(_cfg(**kw), torch.randn(3000, 7)).eval()


def test_survival_loss_matches_the_worked_examples():
    logits = torch.zeros(2, 731)  # hazard 0.5 on every day
    one = sf.discrete_survival_loss(logits[:1], torch.tensor([4]), torch.tensor([1]))
    assert one.item() == pytest.approx(4 * np.log(2))  # log h4 + three terms log(1 - h)
    cens = sf.discrete_survival_loss(logits[:1], torch.tensor([3]), torch.tensor([0]))
    assert cens.item() == pytest.approx(3 * np.log(2))
    # a spell with 2 days already over before observation starts counts only days 3 and 4
    left = sf.discrete_survival_loss(logits[:1], torch.tensor([4]), torch.tensor([1]), torch.tensor([2]))
    assert left.item() == pytest.approx(2 * np.log(2))


def test_later_bin_is_never_trained():
    # duration 731, censored: the survived days are 1..730 and the bin 731 gets no term
    logits = torch.zeros(1, 731, requires_grad=True)
    sf.discrete_survival_loss(logits, torch.tensor([731]), torch.tensor([0])).backward()
    assert logits.grad[0, 730].item() == 0.0 and logits.grad[0, 729].item() != 0.0


def test_dose_loss_is_the_plain_cross_entropy_and_ignores_padding_and_no_visit_rows():
    logits = torch.tensor([[0.0, 0.0, 9.0], [0.0, 10.0, 0.0]])
    label, mask = torch.tensor([[1, 0, 0], [1, 0, 0]]), torch.tensor([[True, True, False], [True, True, True]])
    # row 0: two real slots with loss log 2 each (the padded slot with loss 9 is ignored); row 1: log 2, 10 and log 2
    both = sf.dose_loss(logits, label, mask)
    assert both.item() == pytest.approx((2 * np.log(2) + (np.log(2) + 10.0 + np.log(2))) / 5, abs=1e-3)
    no_visit = sf.dose_loss(logits, label, mask, torch.tensor([1.0, 0.0]))  # a spell with no visit has no dose label
    assert no_visit.item() == pytest.approx(np.log(2))


def test_forward_shapes_parameters_and_padding_does_not_matter():
    model = _model()
    b = _batch()
    h, d = model(b)
    assert h.shape == (4, 731) and d.shape == (4, 6) and torch.isfinite(h).all() and torch.isfinite(d).all()
    b2 = {k: v.clone() for k, v in b.items()}
    b2["history_disease_tokens"][:, :2] = 3  # change the padded visits: the output must not change
    b2["history_visit_day_number"][:, :2] = 7
    h2, d2 = model(b2)
    assert torch.allclose(h, h2, atol=1e-6) and torch.allclose(d, d2, atol=1e-6)
    big = sf.SurvFormer(sf.SurvFormerConfig(**sf.SIZES["medium"], n_diseases=40, n_products=100, n_regimens=60), torch.zeros(10, 7))
    assert 500_000 < sf.count_parameters(big) < 2_000_000


def test_a_visit_does_not_see_later_visits():
    model = _model()
    b = _batch()
    h1 = model.encoder(b)
    b2 = {k: v.clone() for k, v in b.items()}
    b2["history_disease_tokens"][:, -1] = 2  # change the last visit only
    h2 = model.encoder(b2)
    assert torch.allclose(h1[:, :-1], h2[:, :-1], atol=1e-6) and not torch.allclose(h1[:, -1], h2[:, -1])


def test_dropped_visits_are_a_feature():
    model = _model()
    b = _batch()
    h1 = model.encoder(b)
    b2 = dict(b, visit_count=torch.full((4,), 30))
    assert not torch.allclose(h1[:, -1], model.encoder(b2)[:, -1])


def test_candidate_slots_have_no_position_and_do_not_see_each_other():
    model = _model()
    b = _batch()
    day = b["duration_days"]
    h = model.encoder(b)
    base = model.dose(b, h, day)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    keys = [k for k in b if k.startswith("candidate_")]
    bp = {k: (v[:, perm] if k in keys else v) for k, v in b.items()}
    assert torch.allclose(model.dose(bp, h, day), base[:, perm], atol=1e-6)  # a permutation of slots permutes the logits
    # changing one candidate never changes another candidate's logit
    b3 = {k: v.clone() for k, v in b.items()}
    b3["candidate_regimen_token"][:, 0] = 4
    b3["candidate_disease_token"][:, 0] = 5
    out = model.dose(b3, h, day)
    assert torch.allclose(out[:, 1:], base[:, 1:], atol=1e-6) and not torch.allclose(out[:, 0], base[:, 0])


def test_splitting_the_candidates_into_two_rows_gives_the_same_probabilities():
    model = _model()
    b = _batch()
    h, p, d = sf.predict_arrays(model, b)
    first = {k: (v[:, :3] if k.startswith("candidate_") else v) for k, v in b.items()}
    second = {k: (v[:, 3:] if k.startswith("candidate_") else v) for k, v in b.items()}
    h1, p1, d1 = sf.predict_arrays(model, first)
    h2, p2, d2 = sf.predict_arrays(model, second)
    assert torch.allclose(torch.cat([p1, p2], 1), p, atol=1e-6) and torch.equal(d1, d) and torch.equal(d2, d)
    assert torch.allclose(h1, h, atol=1e-6)


def test_median_day_example_and_predict_arrays_closes_the_distribution():
    h = torch.full((1, 731), 0.01)
    assert sf.median_day(h, torch.zeros(1, dtype=torch.long)).item() == 69
    assert sf.median_day(h, torch.tensor([50])).item() == 119  # waiting does not change a constant hazard: 50 + 69
    model = _model()
    hz, pr, day = sf.predict_arrays(model, _batch())
    assert (hz[:, -1] == 1).all() and (hz[:, :-1] < 1).all() and ((pr >= 0) & (pr <= 1)).all() and (day >= 1).all()


def test_gru_fallback_has_the_same_interface():
    model = _model(encoder="gru")
    h, d = model(_batch())
    assert h.shape == (4, 731) and d.shape == (4, 6)


def test_a_day_changes_the_dose_probabilities_through_the_due_date():
    model = _model()
    b = _batch()
    _, d1 = model(b, torch.full((4,), 10))
    _, d2 = model(b, torch.full((4,), 300))
    assert not torch.allclose(d1, d2)


def test_the_age_of_the_open_planned_dose_enters_as_log_one_plus_days():
    b = _batch(B=1, K=3)
    b["candidate_open_planned_dose_age_days"] = torch.tensor([[0, 2799, -1]])
    x = sf.DoseHead._numbers(b, torch.tensor([10]))
    age, has = x[0, :, 4], x[0, :, 5]
    assert age[0].item() == pytest.approx(0.0) and has[0].item() == 1  # created today: log(1 + 0) = 0
    assert age[1].item() == pytest.approx(np.log1p(2799) / 8.0) and age[1].item() < 1.0
    assert age[2].item() == 0.0 and has[2].item() == 0  # no such dose: 0 and flag 0
