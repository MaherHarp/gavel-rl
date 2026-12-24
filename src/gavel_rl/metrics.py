"""Specialization and routing metrics.

These functions take plain numpy arrays, so they apply to *any* system that
routes inputs to one of several policies or models: an RL ensemble, a
mixture-of-experts layer, or an LLM router choosing among models.  The two
basic objects are

* an **allocation matrix** ``A[task, agent]``: how often each agent held
  control on each task (counts or shares), and
* a **performance matrix** ``P[task, agent]``: the score of each agent when
  it is forced to handle each task alone.
"""

from __future__ import annotations

import numpy as np


def _entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def routing_mutual_information(alloc: np.ndarray, task_weights: np.ndarray | None = None) -> float:
    """Normalised mutual information I(task; controller) / H(task) in [0, 1].

    ``alloc`` holds counts (or per-task shares, combined with ``task_weights``).
    0 means control does not depend on the task; 1 means the controller
    identifies the task exactly (perfect task-specific routing).
    """
    a = np.asarray(alloc, dtype=float)
    if task_weights is not None:
        rows = a.sum(1, keepdims=True)
        a = np.divide(a, rows, out=np.zeros_like(a), where=rows > 0) * np.asarray(task_weights)[:, None]
    joint = a / a.sum()
    pt, pc = joint.sum(1), joint.sum(0)
    h_t = _entropy(pt)
    if h_t == 0:
        return 0.0
    mi = _entropy(pt) + _entropy(pc) - _entropy(joint.ravel())
    return float(np.clip(mi / h_t, 0.0, 1.0))


def effective_agents(alloc: np.ndarray) -> float:
    """exp(entropy of the overall load distribution): 1 = one agent does everything."""
    load = np.asarray(alloc, dtype=float).sum(0)
    return float(np.exp(_entropy(load / load.sum())))


def js_divergence(p: np.ndarray, q: np.ndarray, axis: int = -1) -> np.ndarray:
    """Jensen-Shannon divergence (natural log, so in [0, ln 2])."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = 0.5 * (p + q)

    def kl(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(a > 0, a * (np.log(a) - np.log(np.maximum(b, 1e-300))), 0.0)
        return t.sum(axis)

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def pairwise_policy_divergence(probs: np.ndarray) -> np.ndarray:
    """Mean JS divergence between agents' action distributions over states.

    ``probs [S, N, A]`` -> ``[N, N]`` matrix normalised by ln 2, so 0 =
    identical policies and 1 = disjoint action supports on every state.
    """
    probs = np.asarray(probs, float)
    n = probs.shape[1]
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            out[i, j] = out[j, i] = js_divergence(probs[:, i], probs[:, j]).mean() / np.log(2)
    return out


def mean_offdiag(m: np.ndarray) -> float:
    m = np.asarray(m, float)
    n = m.shape[0]
    if n < 2:
        return 0.0
    return float((m.sum() - np.trace(m)) / (n * (n - 1)))


def oracle_score(perf: np.ndarray) -> float:
    """Mean over tasks of the best agent's score: an oracle selector per task."""
    return float(np.asarray(perf, float).max(1).mean())


def best_single_score(perf: np.ndarray) -> float:
    """Score of the best agent if it had to handle every task alone."""
    return float(np.asarray(perf, float).mean(0).max())


def complementarity(perf: np.ndarray) -> float:
    """Oracle score minus best single-agent score (>= 0).

    Zero when one agent is best (or tied) everywhere, i.e. the ensemble is
    redundant; positive when different agents are best on different tasks.
    """
    return oracle_score(perf) - best_single_score(perf)


def specialization_index(perf: np.ndarray, floor: np.ndarray | float | None = None) -> float:
    """How much each agent's skill is concentrated on its own best tasks, in [0, 1].

    Scores are min-max normalised per task (``floor`` = the worst score, e.g.
    a random policy, defaults to the per-task minimum over agents).  For each
    agent we take the share of its normalised skill mass on its argmax task
    and rescale so that a uniformly skilled agent gets 0 and an agent that is
    competent on exactly one task gets 1; the result is averaged over agents.
    """
    p = np.asarray(perf, float)
    n_tasks = p.shape[0]
    lo = p.min(1, keepdims=True) if floor is None else np.broadcast_to(np.asarray(floor, float).reshape(-1, 1), (n_tasks, 1))
    hi = p.max(1, keepdims=True)
    z = np.divide(p - lo, hi - lo, out=np.zeros_like(p), where=(hi - lo) > 1e-12).clip(0, 1)
    mass = z.sum(0)
    share = np.divide(z.max(0), mass, out=np.full(p.shape[1], 1.0 / n_tasks), where=mass > 0)
    if n_tasks < 2:
        return 0.0
    return float(((share - 1.0 / n_tasks) / (1 - 1.0 / n_tasks)).mean())


def routing_efficiency(auction: float, random: float, oracle: float) -> float:
    """(R_auction - R_random) / (R_oracle - R_random): 0 = random routing, 1 = oracle routing."""
    d = oracle - random
    return float((auction - random) / d) if abs(d) > 1e-12 else float("nan")


def routing_accuracy(alloc: np.ndarray, perf: np.ndarray, tol: float = 0.0, rel_tol: float = 0.0) -> float:
    """Fraction of decisions given to a best agent for that task.

    An agent counts as best if its score is within ``tol`` (absolute) or within
    ``rel_tol`` times the task's score range (max - min over agents) of the
    best agent, so that near-ties are not resolved by evaluation noise.
    """
    a, p = np.asarray(alloc, float), np.asarray(perf, float)
    rng = p.max(1, keepdims=True) - p.min(1, keepdims=True)
    good = p >= p.max(1, keepdims=True) - np.maximum(tol, rel_tol * rng)
    return float((a * good).sum() / a.sum())


def specialization_report(alloc: np.ndarray, perf: np.ndarray | None = None, probs: np.ndarray | None = None,
                          auction_score: float | None = None, random_score: float | None = None) -> dict:
    """All metrics that the given inputs support, as a flat dict."""
    out = {"routing_mi": routing_mutual_information(alloc), "effective_agents": effective_agents(alloc)}
    if perf is not None:
        out.update(oracle=oracle_score(perf), best_single=best_single_score(perf),
                   complementarity=complementarity(perf), specialization_index=specialization_index(perf),
                   routing_accuracy=routing_accuracy(alloc, perf, rel_tol=0.05))
        if auction_score is not None and random_score is not None:
            out["routing_efficiency"] = routing_efficiency(auction_score, random_score, oracle_score(perf))
    if probs is not None:
        out["policy_divergence"] = mean_offdiag(pairwise_policy_divergence(probs))
    return out


# ---------------------------------------------------------------------------
# Aggregation with uncertainty (Agarwal et al., 2021 style)
# ---------------------------------------------------------------------------


def iqm(x: np.ndarray) -> float:
    """Interquartile mean."""
    x = np.sort(np.asarray(x, float).ravel())
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def bootstrap_ci(x: np.ndarray, stat=np.mean, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI of ``stat`` over the first axis (runs)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = np.array([stat(x[i]) for i in idx])
    return float(stat(x)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def prob_improvement(x: np.ndarray, y: np.ndarray) -> float:
    """P(X > Y) for independent draws (Mann-Whitney), ties count one half."""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    gt = (x[:, None] > y[None, :]).mean()
    eq = (x[:, None] == y[None, :]).mean()
    return float(gt + 0.5 * eq)
