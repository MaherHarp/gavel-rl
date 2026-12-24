import math

import numpy as np
import pytest
import torch

from gavel_rl.mechanism import (BidNormalizer, allocate, compute_bids, credit_weights, sample_controller,
                                winner_mask)


def test_wta_puts_all_mass_on_highest_eligible_bidder():
    bids = torch.tensor([[0.1, 0.9, 0.5], [3.0, 1.0, 2.0]])
    eligible = torch.tensor([[True, False, True], [True, True, True]])
    w, top = allocate("wta", bids, eligible)
    assert top is None
    assert torch.equal(w, torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]))


def test_proportional_is_softmax_and_respects_eligibility():
    bids = torch.tensor([[1.0, 2.0, 3.0]])
    w, _ = allocate("proportional", bids, temperature=2.0)
    assert torch.allclose(w, torch.softmax(bids / 2.0, 1))
    w, _ = allocate("proportional", bids, torch.tensor([[True, True, False]]))
    assert w[0, 2] == 0 and torch.isclose(w.sum(), torch.tensor(1.0))


def test_topk_restricts_control_to_k_winners():
    bids = torch.tensor([[0.0, 5.0, 1.0, 4.0]])
    w, top = allocate("topk", bids, k=2)
    assert top.tolist() == [[False, True, False, True]]
    assert w[0, 0] == 0 and w[0, 2] == 0
    assert torch.isclose(w[0, 1] / w[0, 3], torch.tensor(math.e))


def test_topk_with_fewer_eligible_than_k():
    bids = torch.tensor([[0.0, 5.0, 1.0, 4.0]])
    w, top = allocate("topk", bids, torch.tensor([[True, False, False, False]]), k=2)
    assert top.tolist() == [[True, False, False, False]]
    assert torch.allclose(w, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))


def test_epsilon_mixes_uniformly_over_eligible():
    bids = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    el = torch.tensor([[True, True, False, True]])
    w, _ = allocate("wta", bids, el, eps=0.3)
    assert torch.allclose(w, torch.tensor([[0.7 + 0.1, 0.1, 0.0, 0.1]]))


def test_soft_rules_are_differentiable_in_bids():
    bids = torch.randn(5, 4, requires_grad=True)
    for rule in ("proportional", "topk"):
        w, _ = allocate(rule, bids)
        (w * torch.arange(4.0)).sum().backward()
        assert bids.grad is not None and bids.grad.abs().sum() > 0
        bids.grad = None


def test_winner_mask_includes_topk_winners_and_controller():
    c = torch.tensor([2, 0])
    top = torch.tensor([[True, True, False], [True, False, True]])
    assert winner_mask(c, 3, top).tolist() == [[True, True, True], [True, False, True]]
    assert winner_mask(c, 3, None).tolist() == [[False, False, True], [True, False, False]]


def test_credit_rules():
    w = torch.tensor([[0.5, 0.5, 0.0]])
    winners = torch.tensor([[True, False, False]])
    logp = torch.log(torch.tensor([[0.9, 0.1, 0.5]]))
    assert credit_weights("all", w, winners, logp).tolist() == [[1.0, 1.0, 1.0]]
    assert credit_weights("winners", w, winners, logp).tolist() == [[1.0, 0.0, 0.0]]
    r = credit_weights("responsibility", w, winners, logp)
    assert torch.allclose(r, torch.tensor([[0.9, 0.1, 0.0]]), atol=1e-6)
    with pytest.raises(ValueError):
        credit_weights("bogus", w, winners, logp)


def test_bids():
    logits = torch.tensor([[[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    values = torch.tensor([[1.0, 2.0]])
    gate = torch.tensor([[0.3, -0.3]])
    assert torch.equal(compute_bids("value", logits, values, gate), values)
    conf = compute_bids("confidence", logits, values, gate)
    assert conf[0, 0] > 0.99 and abs(conf[0, 1]) < 1e-6
    assert torch.equal(compute_bids("gate", logits, values, gate), gate)
    r = compute_bids("random", logits, values, gate, torch.Generator().manual_seed(0))
    assert r.shape == (1, 2) and ((r >= 0) & (r <= 1)).all()


def test_normalizer_is_scale_free():
    norm_a, norm_b = BidNormalizer(momentum=1.0), BidNormalizer(momentum=1.0)
    bids = torch.randn(64, 4)
    a = norm_a(bids)
    b = norm_b(bids * 100 + 7)
    assert torch.allclose(a, b, atol=1e-4)


def test_sample_controller_matches_distribution():
    g = torch.Generator().manual_seed(0)
    w = torch.tensor([[0.2, 0.8]]).expand(20000, 2).contiguous()
    c = sample_controller(w, g)
    assert abs(c.float().mean().item() - 0.8) < 0.02


def test_entropy_gradient_finite_for_extreme_logits():
    from gavel_rl.mechanism import policy_entropy
    logits = torch.tensor([[0.0, 200.0, -300.0]], requires_grad=True)
    policy_entropy(logits).sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_importance_credit_truncated_ratio_to_controller():
    w = torch.tensor([[0.5, 0.5, 0.0]])
    winners = torch.tensor([[True, False, False]])
    logp = torch.log(torch.tensor([[0.2, 0.1, 0.8]]))
    m = credit_weights("importance", w, winners, logp, controller=torch.tensor([0]))
    assert torch.allclose(m, torch.tensor([[1.0, 0.5, 1.0]]))
