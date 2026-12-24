"""Auction-PPO: PPO for an ensemble of agents that bid for control.

At every time-step all N agents observe the state, propose an action
distribution and submit a bid.  An auction rule turns bids into a controller
distribution, a controller is sampled, and its action is executed.  After a
rollout, every agent i is updated with a clipped PPO objective on the
executed actions, weighted per time-step by the credit rule:

    L_i = (1/|D|) sum_t m_{t,i} [ -min(r_{t,i} A_{t,i}, clip(r_{t,i}) A_{t,i})
                                  + c_v (V_i(s_t) - R_{t,i})^2 - c_H H(pi_i(.|s_t)) ]

with ratio r_{t,i} = pi_i(a_t|s_t) / pi_i^old(a_t|s_t) and advantages A_{t,i}
from GAE on agent i's own value head.  Under "winners" credit an agent's
value head therefore estimates the return when *it* holds control, which is
exactly what a value-based bid should report.  A learned gate (bid="gate")
is trained as a high-level policy over controllers with its own clipped
surrogate on log w_{c_t}.
"""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .envs import VecEnv, make_suite
from .mechanism import (AUCTION_RULES, BID_SCHEMES, CREDIT_RULES, BidNormalizer, allocate,
                        compute_bids, credit_weights, policy_entropy, sample_controller, winner_mask)
from .model import BiddingEnsemble


def validate(cfg: Config) -> None:
    if cfg.bid not in BID_SCHEMES:
        raise ValueError(f"bid must be one of {BID_SCHEMES}")
    if cfg.rule not in AUCTION_RULES:
        raise ValueError(f"rule must be one of {AUCTION_RULES}")
    if cfg.credit not in CREDIT_RULES:
        raise ValueError(f"credit must be one of {CREDIT_RULES}")
    if cfg.bid == "gate" and cfg.rule == "wta" and cfg.n_agents > 1:
        raise ValueError("a learned gate needs a soft rule (proportional or topk): "
                         "winner-take-all is not differentiable in the bids")
    if not 0.0 <= cfg.overlap <= 1.0:
        raise ValueError("overlap must be in [0, 1]")
    if cfg.episode_assignment not in ("owner", "random", "none"):
        raise ValueError("episode_assignment must be owner | random | none")
    if cfg.trainable not in ("all", "value_heads"):
        raise ValueError("trainable must be all | value_heads")


def ppo_objective(ratio: torch.Tensor, adv: torch.Tensor, clip: float, dual_clip: float) -> torch.Tensor:
    """Clipped surrogate with dual clipping (Ye et al., 2020).

    Under shared credit an agent is updated on actions that *another* agent
    chose, so pi_i^old(a|s) can be tiny and the ratio huge.  For negative
    advantages the standard clipped objective is then unbounded below; dual
    clipping bounds it at ``dual_clip * A``.
    """
    obj = torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    if dual_clip > 1.0:
        obj = torch.where(adv < 0, torch.max(obj, dual_clip * adv), obj)
    return obj


class Mechanism:
    """Bundles a bid scheme, auction rule and credit rule (used by training and evaluation)."""

    """Bid scheme + auction rule + credit rule, with optional commitment.

    ``commit`` sets how long an auction outcome holds: 1 = a new auction at
    every time-step, k > 1 = every k steps, 0 = once per episode.  While an
    outcome holds, the controller, its controller distribution and the
    winner set are carried forward, so credit goes to the agents that won the
    auction that put the controller in charge.
    """

    def __init__(self, bid: str, rule: str, credit: str = "winners", topk: int = 2,
                 temperature: float = 1.0, eps: float = 0.0, normalizer: BidNormalizer | None = None,
                 commit: int = 1):
        self.bid, self.rule, self.credit = bid, rule, credit
        self.topk, self.temperature, self.eps = topk, temperature, eps
        self.normalizer = normalizer if normalizer is not None else BidNormalizer()
        self.commit = commit
        self._hold: dict | None = None

    @property
    def name(self) -> str:
        return f"{self.bid}/{self.rule}" + ("" if self.commit == 1 else f"/c{self.commit or 'ep'}")

    def new_episodes(self, mask) -> None:
        """Force a fresh auction for environments that start a new episode."""
        if self._hold is not None:
            self._hold["left"][torch.as_tensor(mask, dtype=torch.bool)] = 0

    def reset_hold(self) -> None:
        self._hold = None

    def bids(self, logits, values, gate, generator=None, update_norm: bool = False):
        raw = compute_bids(self.bid, logits, values, gate, generator)
        if self.bid in ("value", "confidence"):
            return self.normalizer(raw, update=update_norm)
        return raw

    def allocate(self, bids, eligible):
        return allocate(self.rule, bids, eligible, self.eps, self.topk, self.temperature)

    @torch.no_grad()
    def act(self, model, obs: torch.Tensor, eligible: torch.Tensor, generator=None,
            update_norm: bool = False, forced: torch.Tensor | None = None) -> dict:
        """One decision for a batch of states.  ``forced`` overrides the controller."""
        logits, values, gate = model(obs)
        B, N, _ = logits.shape
        bids = self.bids(logits, values, gate, generator, update_norm)
        w, top = self.allocate(bids, eligible)
        c = forced if forced is not None else sample_controller(w, generator)
        winners = winner_mask(c, N, top)
        auction = torch.ones(B, dtype=torch.bool)
        if self.commit != 1 and forced is None:
            h = self._hold
            if h is None or h["c"].shape[0] != B:
                h = self._hold = dict(c=c.clone(), w=w.clone(), win=winners.clone(),
                                      left=torch.zeros(B, dtype=torch.long))
            held = h["left"] > 0
            auction = ~held
            c = torch.where(held, h["c"], c)
            w = torch.where(held[:, None], h["w"], w)
            winners = torch.where(held[:, None], h["win"], winners)
            span = self.commit if self.commit > 1 else 1 << 30
            h["c"], h["w"], h["win"] = c.clone(), w.clone(), winners.clone()
            h["left"] = torch.where(held, h["left"] - 1, torch.full_like(h["left"], span - 1))
        ctrl_logits = logits[torch.arange(B), c]
        a = torch.multinomial(torch.softmax(ctrl_logits, -1), 1, generator=generator).squeeze(1)
        logp_all = F.log_softmax(logits, -1).gather(2, a.view(B, 1, 1).expand(B, N, 1)).squeeze(2)
        m = credit_weights(self.credit, w, winners, logp_all, c)
        return dict(action=a, controller=c, logp=logp_all, values=values, w=w, credit=m, auction=auction,
                    logw=torch.log(w[torch.arange(B), c].clamp(min=1e-12)), bids=bids, logits=logits)


class Trainer:
    def __init__(self, cfg: Config, model: BiddingEnsemble | None = None):
        validate(cfg)
        self.cfg = cfg
        torch.set_num_threads(cfg.torch_threads)
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.gen = torch.Generator().manual_seed(cfg.seed)
        self.suite = make_suite(cfg.suite, **dict(cfg.suite_kwargs))
        self.env = VecEnv(self.suite, cfg.n_envs, cfg.seed)
        self.model = model if model is not None else BiddingEnsemble(
            self.env.obs_shape, self.env.n_actions, cfg.n_agents, cfg.feat_dim,
            cfg.head_hidden, cfg.shared_torso)
        params = (self.model.parameters() if cfg.trainable == "all"
                  else list(self.model.v.parameters()))
        self.opt = torch.optim.Adam(params, lr=cfg.lr, eps=1e-5)
        self.mech = Mechanism(cfg.bid, cfg.rule, cfg.credit, cfg.topk, cfg.temperature, cfg.auction_eps,
                              commit=cfg.commit)
        self.N = cfg.n_agents
        self.history: list[dict] = []
        self.steps = 0

    # -- episode-level eligibility (task overlap) ---------------------------------
    def _eligibility(self, task: int) -> np.ndarray:
        N, cfg = self.N, self.cfg
        if cfg.episode_assignment == "none":
            return np.ones(N, dtype=bool)
        if cfg.episode_assignment == "random":
            el = np.zeros(N, dtype=bool)
            el[self.rng.integers(N)] = True
            return el
        el = self.rng.random(N) < cfg.overlap
        el[task % N] = True
        return el

    def _active_tasks(self) -> list[int] | None:
        if not self.cfg.schedule:
            return None
        frac = self.steps / max(1, self.cfg.total_steps)
        active = None
        for start, tasks in self.cfg.schedule:
            if frac >= start:
                active = tasks
        return active

    # -- training loop ----------------------------------------------------------------
    def train(self, callback: Callable[[dict], None] | None = None, checkpoints: tuple = (),
              on_checkpoint: Callable[["Trainer", float], None] | None = None) -> list[dict]:
        """Train for ``cfg.total_steps``.  ``on_checkpoint(self, frac)`` runs once the step
        count first reaches each fraction in ``checkpoints``."""
        cfg, env, N = self.cfg, self.env, self.N
        T, B = cfg.n_steps, cfg.n_envs
        active = self._active_tasks()
        if active is not None:
            env.set_active(active)
        obs = env.reset()
        eligible = np.stack([self._eligibility(t) for t in env.tasks])
        n_updates = math.ceil(cfg.total_steps / (T * B))
        alloc = np.zeros((env.n_tasks, N))
        episodes: list[tuple[int, float, int]] = []
        t0, last_steps = time.time(), 0
        pending = sorted(checkpoints)
        self.mech.reset_hold()

        for update in range(1, n_updates + 1):
            new_active = self._active_tasks()
            if new_active is not None and new_active != active:
                active = new_active
                env.set_active(active)  # takes effect at each env's next episode
            buf = {k: [] for k in ("obs", "action", "controller", "logp", "values", "credit",
                                   "logw", "auction", "eligible", "reward", "done", "task")}
            for _ in range(T):
                obs_t = torch.from_numpy(obs)
                el_t = torch.from_numpy(eligible)
                out = self.mech.act(self.model, obs_t, el_t, self.gen, update_norm=True)
                tasks = env.tasks
                next_obs, rew, done, new_ep = env.step(out["action"].numpy())
                np.add.at(alloc, (tasks, out["controller"].numpy()), 1)
                for k in ("action", "controller", "logp", "values", "credit", "logw", "auction"):
                    buf[k].append(out[k])
                buf["obs"].append(obs_t)
                buf["eligible"].append(el_t)
                buf["reward"].append(torch.from_numpy(rew))
                buf["done"].append(torch.from_numpy(done))
                buf["task"].append(torch.from_numpy(tasks))
                for i in np.flatnonzero(new_ep):
                    eligible[i] = self._eligibility(env.envs[i].task)
                self.mech.new_episodes(new_ep)
                obs = next_obs
                self.steps += B
            episodes.extend(env.pop_finished())
            with torch.no_grad():
                _, last_values, _ = self.model(torch.from_numpy(obs))
            batch = {k: torch.stack(v) for k, v in buf.items()}
            stats = self._update(batch, last_values)

            if update % cfg.log_every == 0 or update == n_updates:
                now = time.time()
                row = self._log_row(alloc, episodes, stats, (self.steps - last_steps) / (now - t0))
                self.history.append(row)
                if callback:
                    callback(row)
                alloc[:] = 0
                episodes = []
                t0, last_steps = now, self.steps
            while pending and self.steps >= pending[0] * cfg.total_steps:
                frac = pending.pop(0)
                if on_checkpoint:
                    on_checkpoint(self, frac)
        return self.history

    def _log_row(self, alloc, episodes, stats, fps) -> dict:
        n_tasks = self.env.n_tasks
        ret = [[] for _ in range(n_tasks)]
        for task, r, _ in episodes:
            ret[task].append(r)
        tot = alloc.sum(1, keepdims=True)
        share = np.divide(alloc, tot, out=np.zeros_like(alloc), where=tot > 0)
        load = alloc.sum(0) / max(1.0, alloc.sum())
        load_h = float(-(load[load > 0] * np.log(load[load > 0])).sum())
        return dict(step=self.steps,
                    task_return=[float(np.mean(r)) if r else float("nan") for r in ret],
                    mean_return=float(np.mean([np.mean(r) for r in ret if r])) if episodes else float("nan"),
                    allocation=share.tolist(), effective_agents=float(np.exp(load_h)),
                    bid_scale=self.mech.normalizer.scale, fps=float(fps), **stats)

    def _update(self, b: dict, last_values: torch.Tensor) -> dict:
        cfg, N = self.cfg, self.N
        T, B = b["reward"].shape
        values, rewards, dones = b["values"], b["reward"], b["done"].float()
        adv = torch.zeros_like(values)
        lastgae = torch.zeros(B, N)
        for t in reversed(range(T)):
            nxt = last_values if t == T - 1 else values[t + 1]
            nonterm = (1.0 - dones[t]).unsqueeze(1)
            delta = rewards[t].unsqueeze(1) + cfg.gamma * nxt * nonterm - values[t]
            lastgae = delta + cfg.gamma * cfg.gae_lambda * nonterm * lastgae
            adv[t] = lastgae
        returns = adv + values

        flat = lambda x: x.reshape(T * B, *x.shape[2:])  # noqa: E731
        obs, act, ctrl = flat(b["obs"]), flat(b["action"]), flat(b["controller"])
        old_logp, credit, old_logw = flat(b["logp"]), flat(b["credit"]), flat(b["logw"])
        eligible, adv, returns = flat(b["eligible"]), flat(adv), flat(returns)
        auction = flat(b["auction"]).float()

        # Per-agent advantage normalisation, weighted by credit.
        wsum = credit.sum(0).clamp(min=1e-8)
        mu = (credit * adv).sum(0) / wsum
        sd = ((credit * (adv - mu) ** 2).sum(0) / wsum).sqrt()
        adv_n = (adv - mu) / (sd + 1e-8)

        M = T * B
        mb = M // cfg.minibatches
        logs = {k: 0.0 for k in ("pg_loss", "v_loss", "entropy", "gate_loss", "clipfrac")}
        logs["skipped"] = 0
        count = 0
        use_gate = cfg.bid == "gate" and N > 1 and cfg.trainable == "all"
        route_frac = F.one_hot(ctrl, N).float().mean(0)
        for _ in range(cfg.epochs):
            perm = torch.randperm(M, generator=self.gen)
            for s in range(0, M, mb):
                idx = perm[s:s + mb]
                logits, v, gate = self.model(obs[idx])
                logp = F.log_softmax(logits, -1)
                new_logp = logp.gather(2, act[idx].view(-1, 1, 1).expand(-1, N, 1)).squeeze(2)
                ratio = (new_logp - old_logp[idx]).clamp(-20.0, 20.0).exp()
                a = adv_n[idx]
                m = credit[idx]
                pg = -ppo_objective(ratio, a, cfg.clip, cfg.dual_clip)
                pg_loss = torch.where(m > 0, m * pg, torch.zeros_like(pg)).sum() / len(idx)
                v_loss = 0.5 * (m * (v - returns[idx]) ** 2).sum() / len(idx)
                ent = (m * policy_entropy(logits)).sum() / len(idx)
                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent
                if cfg.trainable == "value_heads":
                    loss = cfg.vf_coef * v_loss
                gate_loss = torch.zeros(())
                if use_gate:
                    w_new, _ = self.mech.allocate(gate, eligible[idx])
                    c = ctrl[idx]
                    logw_new = torch.log(w_new[torch.arange(len(idx)), c].clamp(min=1e-12))
                    g_ratio = (logw_new - old_logw[idx]).clamp(-20.0, 20.0).exp()
                    a_c = adv_n[idx][torch.arange(len(idx)), c]
                    g_obj = ppo_objective(g_ratio, a_c, cfg.clip, cfg.dual_clip)
                    au = auction[idx]  # only steps where an auction actually took place
                    gate_loss = -(au * g_obj).sum() / au.sum().clamp(min=1.0)
                    if cfg.balance_coef > 0:
                        gate_loss = gate_loss + cfg.balance_coef * N * (route_frac * w_new.mean(0)).sum()
                    loss = loss + cfg.gate_coef * gate_loss
                if not torch.isfinite(loss):
                    logs["skipped"] += 1  # never seen with dual clipping; kept as a guard
                    continue
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    cf = ((ratio - 1).abs() > cfg.clip).float()
                    logs["clipfrac"] += float((m * cf).sum() / m.sum().clamp(min=1e-8))
                logs["pg_loss"] += pg_loss.item()
                logs["v_loss"] += v_loss.item()
                logs["entropy"] += ent.item()
                logs["gate_loss"] += gate_loss.item()
                count += 1
        skipped = logs.pop("skipped")
        out = {k: v / max(1, count) for k, v in logs.items()}
        out["skipped"] = skipped
        return out

    # -- persistence --------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {"config": self.cfg.to_dict(), "model": self.model.state_dict(),
                "normalizer": self.mech.normalizer.state_dict(), "steps": self.steps}

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)


def load_model(path: str) -> tuple[Config, BiddingEnsemble, BidNormalizer]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ckpt["config"])
    suite = make_suite(cfg.suite, **dict(cfg.suite_kwargs))
    env = VecEnv(suite, 1, 0)
    model = BiddingEnsemble(env.obs_shape, env.n_actions, cfg.n_agents, cfg.feat_dim,
                            cfg.head_hidden, cfg.shared_torso)
    model.load_state_dict(ckpt["model"])
    norm = BidNormalizer()
    norm.load_state_dict(ckpt["normalizer"])
    return cfg, model, norm
