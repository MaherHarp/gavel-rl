import numpy as np
import pytest
import torch

from gavel_rl.config import Config
from gavel_rl.envs import VecEnv, make_suite
from gavel_rl.evaluate import evaluate_mechanisms, performance_matrix
from gavel_rl.model import BiddingEnsemble, count_params, matched_head_hidden
from gavel_rl.trainer import Mechanism, Trainer, validate


def small(**kw):
    base = dict(suite="conflict", n_envs=8, n_steps=32, total_steps=8 * 32 * 4, log_every=1, eval_episodes=4)
    base.update(kw)
    return Config(**base)


@pytest.mark.parametrize("bid,rule,credit", [
    ("value", "wta", "winners"), ("confidence", "proportional", "all"), ("random", "topk", "winners"),
    ("gate", "proportional", "responsibility"), ("gate", "topk", "winners"), ("value", "topk", "responsibility"),
    ("confidence", "wta", "importance"),
])
def test_every_mechanism_trains(bid, rule, credit):
    tr = Trainer(small(bid=bid, rule=rule, credit=credit))
    hist = tr.train()
    assert len(hist) == 4 and hist[-1]["step"] == 8 * 32 * 4
    assert all(np.isfinite(hist[-1][k]) for k in ("pg_loss", "v_loss", "entropy"))
    for p in tr.model.parameters():
        assert torch.isfinite(p).all()


def test_gate_wta_rejected():
    with pytest.raises(ValueError):
        validate(Config(bid="gate", rule="wta"))


def test_overlap_zero_routes_each_task_to_its_owner():
    tr = Trainer(small(overlap=0.0, auction_eps=0.0, n_agents=4))
    hist = tr.train()
    alloc = np.array(hist[-1]["allocation"])
    assert np.allclose(alloc, np.eye(4))


def test_winners_credit_leaves_losing_heads_untouched():
    """With overlap 0 the head of an agent that never wins must not change."""
    cfg = small(overlap=0.0, auction_eps=0.0, n_agents=5, credit="winners")  # 4 tasks, agent 4 never owns one
    tr = Trainer(cfg)
    before = tr.model.pi.weight[4].clone(), tr.model.v.weight[4].clone()
    tr.train()
    assert torch.equal(before[0], tr.model.pi.weight[4])
    assert torch.equal(before[1], tr.model.v.weight[4])
    tr2 = Trainer(small(overlap=0.0, auction_eps=0.0, n_agents=5, credit="all"))
    b2 = tr2.model.pi.weight[4].clone()
    tr2.train()
    assert not torch.equal(b2, tr2.model.pi.weight[4])


def test_value_head_calibration_only_changes_value_heads():
    tr = Trainer(small(trainable="value_heads", episode_assignment="random"))
    pi0, torso0, v0 = tr.model.pi.weight.clone(), next(tr.model.torso.parameters()).clone(), tr.model.v.weight.clone()
    tr.train()
    assert torch.equal(pi0, tr.model.pi.weight)
    assert torch.equal(torso0, next(tr.model.torso.parameters()))
    assert not torch.equal(v0, tr.model.v.weight)


def test_schedule_switches_active_tasks():
    tr = Trainer(small(schedule=[[0.0, [0]], [0.5, [3]]], n_agents=1))
    hist = tr.train()
    seen_first = [i for i, r in enumerate(hist[0]["task_return"]) if r == r]
    seen_last = [i for i, r in enumerate(hist[-1]["task_return"]) if r == r]
    assert seen_first == [0] and seen_last == [3]


def test_learns_conflict_suite():
    """Sanity: a single agent should learn the cue-following diagnostic quickly."""
    tr = Trainer(Config(suite="conflict", n_agents=1, total_steps=60_000, n_envs=16, n_steps=64, log_every=5,
                        lr=1e-3, seed=1))
    hist = tr.train()
    assert hist[-1]["mean_return"] > 4.0  # horizon 8, random policy ~0.33


def test_matched_capacity():
    shape, A = (20, 7, 7), 7
    h = matched_head_hidden(shape, A, 4)
    big = count_params(BiddingEnsemble(shape, A, 4))
    single = count_params(BiddingEnsemble(shape, A, 1, head_hidden=h))
    assert abs(single - big) / big < 0.02


def test_evaluation_outputs():
    tr = Trainer(small(n_agents=3))
    tr.train()
    suite = make_suite("conflict")
    perf = performance_matrix(tr.model, suite, 4)
    assert perf.shape == (4, 3)
    res = evaluate_mechanisms(tr.model, suite, [Mechanism("value", "wta", normalizer=tr.mech.normalizer),
                                                Mechanism("confidence", "topk")], 4, perf=perf)
    assert set(res["mechanisms"]) == {"value/wta", "confidence/topk"}
    m = res["mechanisms"]["value/wta"]
    assert np.array(m["alloc"]).shape == (4, 3) and 0 <= m["routing_mi"] <= 1
    assert 0 <= res["policy_divergence"] <= 1


def test_envs_shapes():
    for name in ("minigrid", "minatar", "conflict"):
        env = VecEnv(make_suite(name), 2, 0)
        obs = env.reset()
        assert obs.shape == (2, *env.obs_shape) and obs.dtype == np.float32
        obs, r, d, _ = env.step(np.zeros(2, dtype=int))
        assert obs.shape == (2, *env.obs_shape)


@pytest.mark.parametrize("commit", [0, 3])
def test_commitment_holds_controller(commit):
    tr = Trainer(small(commit=commit, bid="random", rule="wta", auction_eps=0.0))
    model, mech = tr.model, tr.mech
    env = VecEnv(make_suite("conflict"), 4, 0)
    obs = env.reset()
    el = torch.ones(4, 4, dtype=torch.bool)
    ctrls, auctions, dones = [], [], []
    for _ in range(12):
        out = mech.act(model, torch.from_numpy(obs), el, tr.gen)
        ctrls.append(out["controller"].clone())
        auctions.append(out["auction"].clone())
        obs, _, done, _ = env.step(out["action"].numpy())
        mech.new_episodes(done)
        dones.append(torch.from_numpy(done))
    for t in range(1, 12):
        held = ~auctions[t]
        assert torch.equal(ctrls[t][held], ctrls[t - 1][held])
        # a new episode always triggers a fresh auction
        assert auctions[t][dones[t - 1]].all()
    if commit == 3:
        steps_since = torch.zeros(4, dtype=torch.long)
        for t in range(12):
            steps_since = torch.where(auctions[t], torch.zeros_like(steps_since), steps_since + 1)
            assert (steps_since < 3).all()


def test_commitment_trains_with_gate():
    hist = Trainer(small(commit=0, bid="gate", rule="proportional")).train()
    assert np.isfinite(hist[-1]["gate_loss"])


def test_episode_commitment_counts_one_decision_per_episode():
    from gavel_rl.evaluate import run_episodes
    tr = Trainer(small(n_agents=3))
    suite = make_suite("conflict")
    mech = Mechanism("random", "wta", commit=0)
    r = run_episodes(tr.model, suite, 0, 8, "auction", mech=mech, n_envs=4)
    assert r["alloc"].sum() == len(r["returns"]) == 8  # one auction per counted episode
    assert r["alloc_steps"].sum() >= r["alloc"].sum()
    r1 = run_episodes(tr.model, suite, 0, 8, "random", commit=0, n_envs=4)
    assert r1["alloc"].sum() == 8
    r2 = run_episodes(tr.model, suite, 0, 8, "random", commit=1, n_envs=4)
    assert r2["alloc"].sum() == r2["alloc_steps"].sum()
