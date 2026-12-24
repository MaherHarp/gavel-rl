"""Bidding schemes, auction rules and credit assignment.

The three pieces are deliberately independent so that each can be varied
while the others are held fixed:

* a **bidding scheme** maps the ensemble's outputs at a state to one bid per
  agent (``bids [B, N]``);
* an **auction rule** maps bids to a *controller distribution* ``w [B, N]``
  over agents and a set of auction winners;
* a **credit rule** maps the auction outcome to per-agent update weights
  ``m [B, N]`` that multiply each agent's PPO loss on that time-step.

All functions are batched torch code and contain no Python loops over
agents, so they cost little next to the network forward pass.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

BID_SCHEMES = ("value", "confidence", "random", "gate")
AUCTION_RULES = ("wta", "proportional", "topk")
CREDIT_RULES = ("all", "winners", "responsibility", "importance")


# ---------------------------------------------------------------------------
# Bidding
# ---------------------------------------------------------------------------


def policy_entropy(logits: torch.Tensor) -> torch.Tensor:
    # -(p * log p) with log p from log_softmax: finite value *and* gradient even when
    # some probabilities underflow to zero (torch.special.entr has an infinite gradient there).
    logp = F.log_softmax(logits, dim=-1)
    return -(logp.exp() * logp).sum(-1)


def compute_bids(scheme: str, logits: torch.Tensor, values: torch.Tensor, gate: torch.Tensor,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """Raw bids ``[B, N]``.

    value       the agent's own state-value estimate V_i(s): "how much return
                do I expect if I am in control from here?"
    confidence  1 - H(pi_i(.|s)) / log|A|: how peaked the agent's policy is.
    random      i.i.d. U(0, 1) bids, a control that yields random allocation.
    gate        a learned gating network's logits (mixture-of-experts router),
                trained end-to-end by policy gradient on the controller choice.
    """
    if scheme == "value":
        return values
    if scheme == "confidence":
        return 1.0 - policy_entropy(logits) / math.log(logits.shape[-1])
    if scheme == "random":
        return torch.rand(values.shape, generator=generator, device=values.device)
    if scheme == "gate":
        return gate
    raise ValueError(f"unknown bidding scheme {scheme!r}; choose from {BID_SCHEMES}")


class BidNormalizer:
    """Scale-free bids: centre across agents and divide by a running scale.

    The scale is an exponential moving average of the cross-agent standard
    deviation of bids, so that a bid gap of 1.0 means "a typical gap".  This
    makes the proportional and Top-K temperatures comparable across bidding
    schemes and reward scales.  Learned gate logits are left untouched.
    """

    def __init__(self, momentum: float = 0.01, eps: float = 1e-8):
        self.momentum, self.eps = momentum, eps
        self.scale: float | None = None

    def __call__(self, bids: torch.Tensor, update: bool = True) -> torch.Tensor:
        centred = bids - bids.mean(dim=1, keepdim=True)
        if bids.shape[1] < 2:
            return centred
        if update:
            s = float(bids.std(dim=1, unbiased=False).mean())
            self.scale = s if self.scale is None else (1 - self.momentum) * self.scale + self.momentum * s
        scale = self.scale if self.scale is not None else 1.0
        return centred / (scale + self.eps)

    def state_dict(self) -> dict:
        return {"scale": self.scale}

    def load_state_dict(self, d: dict) -> None:
        self.scale = d.get("scale")


# ---------------------------------------------------------------------------
# Auctions
# ---------------------------------------------------------------------------


def allocate(rule: str, bids: torch.Tensor, eligible: torch.Tensor | None = None, eps: float = 0.0,
             k: int = 2, temperature: float = 1.0) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Controller distribution ``w [B, N]`` and an optional Top-K winner mask.

    wta           all probability on the highest bidder.
    proportional  w = softmax(bids / temperature): control is shared in
                  proportion to (exponentiated) bids.
    topk          the K highest bidders win; control is split among them by a
                  softmax over their bids; the rest get nothing.

    With probability ``eps`` the controller is instead drawn uniformly from
    the eligible agents (auction exploration).  ``w`` is differentiable with
    respect to ``bids`` for the soft rules, which is what lets a learned gate
    be trained.
    """
    B, N = bids.shape
    if eligible is None:
        eligible = torch.ones_like(bids, dtype=torch.bool)
    masked = bids.masked_fill(~eligible, float("-inf"))
    top_mask = None
    if rule == "wta":
        w = F.one_hot(masked.argmax(dim=1), N).to(bids.dtype)
    elif rule == "proportional":
        w = torch.softmax(masked / temperature, dim=1)
    elif rule == "topk":
        k_eff = min(k, N)
        idx = masked.topk(k_eff, dim=1).indices
        top_mask = torch.zeros_like(eligible).scatter_(1, idx, True) & eligible
        w = torch.softmax(bids.masked_fill(~top_mask, float("-inf")) / temperature, dim=1)
    else:
        raise ValueError(f"unknown auction rule {rule!r}; choose from {AUCTION_RULES}")
    if eps > 0:
        uni = eligible.to(bids.dtype) / eligible.sum(dim=1, keepdim=True).clamp(min=1)
        w = (1 - eps) * w + eps * uni
    return w, top_mask


def sample_controller(w: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    return torch.multinomial(w, 1, generator=generator).squeeze(1)


def winner_mask(controller: torch.Tensor, n_agents: int, top_mask: torch.Tensor | None) -> torch.Tensor:
    """Auction winners: the controller, plus every Top-K winner under ``topk``."""
    m = F.one_hot(controller, n_agents).bool()
    if top_mask is not None:
        m = m | top_mask
    return m


# ---------------------------------------------------------------------------
# Credit assignment
# ---------------------------------------------------------------------------


def credit_weights(rule: str, w: torch.Tensor, winners: torch.Tensor, logp_action: torch.Tensor,
                   controller: torch.Tensor | None = None) -> torch.Tensor:
    """Per-agent update weights ``m [B, N]`` for one time-step.

    all             every agent is updated with the ensemble's experience,
                    whoever was in control (shared credit).
    winners         only the auction winners are updated (selective credit).
    responsibility  soft credit: the posterior probability that agent i
                    produced the executed action, w_i pi_i(a) / sum_j w_j pi_j(a)
                    (as in mixtures of experts and MOSAIC).
    importance      shared credit with truncated importance weights
                    min(1, pi_i(a) / pi_c(a)) relative to the controller c that
                    actually acted, so that learning from another agent's
                    transitions is approximately on-policy for agent i (as in
                    shared-experience actor-critic, Christianos et al. 2020, with
                    V-trace style truncation).  The controller always gets 1.
    """
    if rule == "all":
        return torch.ones_like(w)
    if rule == "winners":
        return winners.to(w.dtype)
    if rule == "responsibility":
        joint = torch.log(w.clamp(min=1e-12)) + logp_action
        return torch.softmax(joint, dim=1)
    if rule == "importance":
        if controller is None:
            raise ValueError("importance credit needs the controller")
        logp_c = logp_action.gather(1, controller.view(-1, 1))
        return torch.exp(logp_action - logp_c).clamp(max=1.0)
    raise ValueError(f"unknown credit rule {rule!r}; choose from {CREDIT_RULES}")
