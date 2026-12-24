"""Bidding ensemble: a shared torso with N agent heads (policy + value) and a gate."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_torso(obs_shape: tuple[int, int, int], feat_dim: int = 128) -> nn.Module:
    c, h, w = obs_shape
    if h == 1 and w == 1:
        return nn.Sequential(nn.Flatten(), nn.Linear(c, feat_dim), nn.ReLU(),
                             nn.Linear(feat_dim, feat_dim), nn.ReLU())
    conv = nn.Sequential(nn.Conv2d(c, 16, 3), nn.ReLU(), nn.Conv2d(16, 32, 3), nn.ReLU(), nn.Flatten())
    with torch.no_grad():
        n = conv(torch.zeros(1, c, h, w)).shape[1]
    return nn.Sequential(conv, nn.Linear(n, feat_dim), nn.ReLU())


class BatchedLinear(nn.Module):
    """N independent linear layers applied in parallel: [B, N, i] -> [B, N, o]."""

    def __init__(self, n: int, i: int, o: int, gain: float = math.sqrt(2)):
        super().__init__()
        w = torch.empty(n, i, o)
        for k in range(n):
            nn.init.orthogonal_(w[k], gain=gain)
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(torch.zeros(n, o))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bni,nio->bno", x, self.weight) + self.bias


class BiddingEnsemble(nn.Module):
    """N agents over a (shared or independent) feature torso.

    Returns ``logits [B, N, A]``, ``values [B, N]`` and ``gate [B, N]``.
    Each agent has its own hidden layer, policy head and value head, so
    agents can differentiate even though they read the same features.
    """

    def __init__(self, obs_shape, n_actions: int, n_agents: int, feat_dim: int = 128,
                 head_hidden: int = 64, shared_torso: bool = True):
        super().__init__()
        self.n_agents, self.n_actions, self.shared_torso = n_agents, n_actions, shared_torso
        if shared_torso:
            self.torso = make_torso(obs_shape, feat_dim)
        else:
            self.torsos = nn.ModuleList(make_torso(obs_shape, feat_dim) for _ in range(n_agents))
        self.hidden = BatchedLinear(n_agents, feat_dim, head_hidden)
        self.pi = BatchedLinear(n_agents, head_hidden, n_actions, gain=0.01)
        self.v = BatchedLinear(n_agents, head_hidden, 1, gain=1.0)
        self.gate = nn.Linear(feat_dim, n_agents)
        nn.init.orthogonal_(self.gate.weight, gain=0.01)
        nn.init.zeros_(self.gate.bias)

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        if self.shared_torso:
            f = self.torso(obs)
            return f.unsqueeze(1).expand(-1, self.n_agents, -1)
        return torch.stack([t(obs) for t in self.torsos], dim=1)

    def forward(self, obs: torch.Tensor):
        f = self.features(obs)
        h = F.relu(self.hidden(f))
        logits = self.pi(h)
        values = self.v(h).squeeze(-1)
        gate = self.gate(f.mean(dim=1))
        return logits, values, gate


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def matched_head_hidden(obs_shape, n_actions: int, n_agents: int, feat_dim: int = 128,
                        head_hidden: int = 64) -> int:
    """Head width for a single agent whose parameter count matches an N-agent ensemble."""
    target = count_params(BiddingEnsemble(obs_shape, n_actions, n_agents, feat_dim, head_hidden))
    lo, hi = head_hidden, head_hidden * n_agents * 4
    while lo < hi:
        mid = (lo + hi) // 2
        if count_params(BiddingEnsemble(obs_shape, n_actions, 1, feat_dim, mid)) < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
