"""Evaluation: task-by-agent performance matrix, auction routing and specialization."""

from __future__ import annotations

import math

import numpy as np
import torch

from .envs import Suite, VecEnv
from .mechanism import BidNormalizer
from .metrics import specialization_report
from .model import BiddingEnsemble
from .trainer import Mechanism


@torch.no_grad()
def run_episodes(model: BiddingEnsemble, suite: Suite, task: int, n_episodes: int, mode: str = "auction",
                 mech: Mechanism | None = None, agent: int | None = None, seed: int = 12345,
                 max_states: int = 0, n_envs: int = 16, commit: int = 1) -> dict:
    """Run ``n_episodes`` of ``task`` and return returns, allocation counts and sampled states.

    mode = "auction" (use ``mech``), "fixed" (agent ``agent`` always in control)
    or "random" (a uniformly random controller, redrawn every ``commit`` steps;
    ``commit=0`` draws once per episode).  Every environment contributes the
    same number of episodes, so short episodes are not over-represented.

    ``alloc`` counts allocation *decisions* (auctions), so under commitment an
    episode counts once however long it lasts; ``alloc_steps`` counts steps.
    """
    n_envs = max(1, min(n_envs, n_episodes))
    quota = math.ceil(n_episodes / n_envs)
    env = VecEnv(suite, n_envs, seed, fixed_task=task)
    gen = torch.Generator().manual_seed(seed)
    N = model.n_agents
    if mech is None:
        mech = Mechanism("random", "wta")
    mech.reset_hold()
    obs = env.reset()
    eligible = torch.ones(n_envs, N, dtype=torch.bool)
    counts = np.zeros(n_envs, dtype=int)
    ep_ret = np.zeros(n_envs)
    returns: list[float] = []
    alloc = np.zeros(N)
    alloc_steps = np.zeros(N)
    held = torch.randint(0, N, (n_envs,), generator=gen)
    left = np.zeros(n_envs, dtype=int)
    ep_start = np.ones(n_envs, dtype=bool)
    states: list[np.ndarray] = []
    rng = np.random.default_rng(seed)
    while (counts < quota).any():
        obs_t = torch.from_numpy(obs)
        forced = None
        if mode == "fixed":
            forced = torch.full((n_envs,), int(agent), dtype=torch.long)
        elif mode == "random":
            fresh = torch.randint(0, N, (n_envs,), generator=gen)
            redraw = torch.from_numpy(left <= 0)
            held = torch.where(redraw, fresh, held)
            left = np.where(left <= 0, (commit if commit > 0 else 1 << 30), left) - 1
            forced = held.clone()
        upd = mech.normalizer.scale is None
        out = mech.act(model, obs_t, eligible, gen, update_norm=upd, forced=forced)
        live = counts < quota
        if mode == "auction":
            decision = out["auction"].numpy()
        elif mode == "random":
            decision = redraw.numpy()
        else:
            decision = ep_start
        np.add.at(alloc, out["controller"].numpy()[live & decision], 1)
        np.add.at(alloc_steps, out["controller"].numpy()[live], 1)
        if max_states and len(states) < max_states:
            take = np.flatnonzero(live & (rng.random(n_envs) < 0.25))
            states.extend(obs[take])
        obs, rew, done, _ = env.step(out["action"].numpy())
        mech.new_episodes(done)
        if mode == "random":
            left[done] = 0
        ep_start = done.copy()
        ep_ret += rew
        for i in np.flatnonzero(done):
            if counts[i] < quota:
                returns.append(float(ep_ret[i]))
                counts[i] += 1
            ep_ret[i] = 0.0
    return {"returns": returns[:n_episodes] if len(returns) >= n_episodes else returns,
            "alloc": alloc, "alloc_steps": alloc_steps, "states": np.array(states[:max_states]) if states else None}


@torch.no_grad()
def action_probs(model: BiddingEnsemble, states: np.ndarray, batch: int = 1024) -> np.ndarray:
    out = []
    for s in range(0, len(states), batch):
        logits, _, _ = model(torch.from_numpy(states[s:s + batch]).float())
        out.append(torch.softmax(logits, -1).numpy())
    return np.concatenate(out)


def performance_matrix(model: BiddingEnsemble, suite: Suite, n_episodes: int, seed: int = 777) -> np.ndarray:
    """P[task, agent]: mean return when ``agent`` controls every step of ``task``."""
    N = model.n_agents
    P = np.zeros((suite.n_tasks, N))
    for j in range(suite.n_tasks):
        for i in range(N):
            P[j, i] = np.mean(run_episodes(model, suite, j, n_episodes, "fixed", agent=i,
                                           seed=seed + 31 * j + i)["returns"])
    return P


def evaluate_mechanisms(model: BiddingEnsemble, suite: Suite, mechanisms: list[Mechanism], n_episodes: int,
                        perf: np.ndarray | None = None, seed: int = 999, states_per_task: int = 400) -> dict:
    """Evaluate the ensemble under each mechanism, plus random routing and the oracle.

    Returns per-task returns for every mechanism, the allocation matrices and a
    specialization report per mechanism.  ``perf`` (the performance matrix) is
    computed if not given.
    """
    N, K = model.n_agents, suite.n_tasks
    if perf is None:
        perf = performance_matrix(model, suite, n_episodes)
    rand_by_commit = {}
    for c in sorted({1} | {m.commit for m in mechanisms}):
        rand_by_commit[c] = np.array([np.mean(run_episodes(model, suite, j, n_episodes, "random", seed=seed + j,
                                                           commit=c)["returns"]) for j in range(K)])
    rand = rand_by_commit[1]
    out = {"perf": perf.tolist(), "random_routing": rand.tolist(),
           "random_routing_by_commit": {str(c): v.tolist() for c, v in rand_by_commit.items()},
           "oracle_routing": perf.max(1).tolist(), "mechanisms": {}}
    all_states = []
    for mech in mechanisms:
        name = mech.name
        task_ret, alloc, alloc_steps = np.zeros(K), np.zeros((K, N)), np.zeros((K, N))
        for j in range(K):
            r = run_episodes(model, suite, j, n_episodes, "auction", mech=mech, seed=seed + 101 * j,
                             max_states=states_per_task if len(all_states) < K else 0)
            task_ret[j] = np.mean(r["returns"])
            alloc[j] = r["alloc"]
            alloc_steps[j] = r["alloc_steps"]
            if r["states"] is not None and len(all_states) < K:
                all_states.append(r["states"])
        rand_m = rand_by_commit[mech.commit]  # random routing at the same commitment
        rep = specialization_report(alloc, perf, auction_score=float(task_ret.mean()), random_score=float(rand_m.mean()))
        out["mechanisms"][name] = {"task_return": task_ret.tolist(), "alloc": alloc.tolist(),
                                   "alloc_steps": alloc_steps.tolist(), "random_routing": rand_m.tolist(), **rep}
    if all_states:
        states = np.concatenate(all_states)
        probs = action_probs(model, states)
        # Mean policy entropy per agent on visited states, normalised by log|A| (1 = uniform, 0 = deterministic).
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.where(probs > 0, probs * np.log(probs), 0.0).sum(-1) / np.log(probs.shape[-1])
        out["policy_entropy"] = float(ent.mean())
        out["policy_entropy_per_agent"] = ent.mean(0).tolist()
        if N > 1:
            from .metrics import mean_offdiag, pairwise_policy_divergence
            div = pairwise_policy_divergence(probs)
            out["policy_divergence"] = mean_offdiag(div)
            out["policy_divergence_matrix"] = div.tolist()
    return out


def default_eval_mechanisms(cfg, normalizer: BidNormalizer) -> list[Mechanism]:
    """The trained mechanism (exploration off)."""
    return [Mechanism(cfg.bid, cfg.rule, cfg.credit, cfg.topk, cfg.temperature, eps=0.0, normalizer=normalizer,
                      commit=cfg.commit)]
