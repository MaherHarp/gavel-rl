"""Experiment configuration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields


@dataclass
class Config:
    # environment
    suite: str = "minigrid"
    suite_kwargs: dict = field(default_factory=dict)
    # Continual schedule: list of [start_fraction, [active task ids]].  Empty = all tasks throughout.
    schedule: list = field(default_factory=list)

    # ensemble
    n_agents: int = 4
    shared_torso: bool = True
    feat_dim: int = 128
    head_hidden: int = 64

    # mechanism
    bid: str = "value"              # value | confidence | random | gate
    rule: str = "wta"               # wta | proportional | topk
    credit: str = "winners"         # all | winners | responsibility | importance
    topk: int = 2
    temperature: float = 1.0
    auction_eps: float = 0.05       # probability of a uniformly random controller
    commit: int = 1                 # steps an auction outcome holds (1 = every step, 0 = whole episode)
    # Task overlap rho in [0, 1]: on an episode of task j the "owner" agent (j mod N)
    # is always eligible to bid and every other agent is eligible with probability rho.
    # rho = 0: each agent trains only on its own task (separate training);
    # rho = 1: every agent competes on every task (fully overlapping).
    overlap: float = 1.0
    # "owner": eligibility from `overlap`; "random": one uniformly random agent per episode
    episode_assignment: str = "owner"
    balance_coef: float = 0.0       # Switch-style load-balancing loss (gate bids only)
    trainable: str = "all"          # all | value_heads (bid calibration phase)

    # PPO
    total_steps: int = 1_000_000
    n_envs: int = 16
    n_steps: int = 128
    epochs: int = 4
    minibatches: int = 4
    lr: float = 5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    dual_clip: float = 3.0          # Ye et al. (2020); <= 1 disables
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    gate_coef: float = 1.0
    max_grad_norm: float = 0.5

    # bookkeeping
    seed: int = 0
    eval_episodes: int = 20
    log_every: int = 10             # updates between log rows
    torch_threads: int = 1
    tag: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    def dumps(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)
