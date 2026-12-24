"""Command line interface: ``gavel train | eval | analyze-log``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict

import numpy as np


def _parse_set(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def cmd_train(a: argparse.Namespace) -> None:
    from .config import Config
    from .trainer import Trainer

    cfg = Config(suite=a.suite, n_agents=a.agents, bid=a.bid, rule=a.rule, credit=a.credit, commit=a.commit,
                 overlap=a.overlap, total_steps=int(float(a.steps)), seed=a.seed, **_parse_set(a.set))
    tr = Trainer(cfg)

    def show(r):
        rets = " ".join(f"{x:6.2f}" for x in r["task_return"])
        print(f"step {r['step']:>9,d} | return/task {rets} | eff. agents {r['effective_agents']:.2f} "
              f"| {r['fps']:.0f} steps/s", flush=True)

    hist = tr.train(show)
    tr.save(a.out)
    with open(a.out.rsplit(".", 1)[0] + ".history.json", "w") as f:
        json.dump(hist, f)
    print(f"saved {a.out}")


def cmd_eval(a: argparse.Namespace) -> None:
    from .envs import make_suite
    from .evaluate import evaluate_mechanisms, performance_matrix
    from .trainer import Mechanism, load_model

    cfg, model, norm = load_model(a.checkpoint)
    suite = make_suite(cfg.suite, **dict(cfg.suite_kwargs))
    mechs = []
    for spec in a.mechanisms or [f"{cfg.bid}/{cfg.rule}"]:
        parts = spec.split("/")
        bid, rule = parts[0], parts[1]
        commit = int(parts[2]) if len(parts) > 2 else cfg.commit
        same = bid == cfg.bid
        mechs.append(Mechanism(bid, rule, cfg.credit, cfg.topk, cfg.temperature, eps=0.0,
                               normalizer=norm if same else None, commit=commit))
    perf = performance_matrix(model, suite, a.episodes)
    res = evaluate_mechanisms(model, suite, mechs, a.episodes, perf=perf)
    names = suite.task_names
    print("performance matrix P[task, agent] (each agent forced to control alone):")
    for j, n in enumerate(names):
        print(f"  {n:>22s} " + " ".join(f"{x:7.2f}" for x in perf[j]))
    print(f"  random routing  {np.mean(res['random_routing']):.3f}   oracle routing {np.mean(res['oracle_routing']):.3f}")
    for name, m in res["mechanisms"].items():
        print(f"\n[{name}] mean return {np.mean(m['task_return']):.3f}")
        for k in ("routing_mi", "effective_agents", "routing_accuracy", "routing_efficiency",
                  "complementarity", "specialization_index"):
            if k in m:
                print(f"  {k:>22s} {m[k]:.3f}")
    if "policy_divergence" in res:
        print(f"\npolicy divergence (mean pairwise JS / ln 2): {res['policy_divergence']:.3f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


def cmd_analyze_log(a: argparse.Namespace) -> None:
    """Specialization report from routing logs of any system (CSV)."""
    from .metrics import specialization_report

    counts: dict = defaultdict(lambda: defaultdict(float))
    scores: dict = defaultdict(lambda: defaultdict(list))
    with open(a.csv, newline="") as f:
        for row in csv.DictReader(f):
            t, g = row[a.task_col], row[a.agent_col]
            counts[t][g] += 1
            if a.score_col and row.get(a.score_col, "") != "":
                scores[t][g].append(float(row[a.score_col]))
    tasks = sorted(counts)
    agents = sorted({g for t in counts for g in counts[t]})
    alloc = np.array([[counts[t][g] for g in agents] for t in tasks])
    perf = None
    if a.score_col:
        perf = np.array([[np.mean(scores[t][g]) if scores[t][g] else np.nan for g in agents] for t in tasks])
        if np.isnan(perf).any():
            print("note: some (task, agent) pairs were never observed; the performance matrix is "
                  "incomplete, so performance-based metrics use observed pairs only (missing = row minimum).",
                  file=sys.stderr)
            row_min = np.nanmin(perf, axis=1, keepdims=True)
            perf = np.where(np.isnan(perf), row_min, perf)
    rep = specialization_report(alloc, perf)
    share = alloc / alloc.sum(1, keepdims=True)
    print("allocation share [task x agent]:")
    print(" " * 24 + " ".join(f"{g[:8]:>8s}" for g in agents))
    for t, r in zip(tasks, share):
        print(f"  {t[:22]:>22s} " + " ".join(f"{x:8.2f}" for x in r))
    print()
    for k, v in rep.items():
        print(f"  {k:>22s} {v:.3f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"tasks": tasks, "agents": agents, "allocation": alloc.tolist(),
                       "performance": None if perf is None else perf.tolist(), **rep}, f, indent=1)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="gavel", description="Auction-based control allocation for modular RL.")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a bidding ensemble with auction-PPO")
    t.add_argument("--suite", default="minigrid", choices=["minigrid", "minatar", "conflict"])
    t.add_argument("--agents", type=int, default=4)
    t.add_argument("--bid", default="value", choices=["value", "confidence", "random", "gate"])
    t.add_argument("--rule", default="wta", choices=["wta", "proportional", "topk"])
    t.add_argument("--credit", default="winners", choices=["all", "winners", "responsibility", "importance"])
    t.add_argument("--commit", type=int, default=0, help="steps an auction holds; 0 = whole episode")
    t.add_argument("--overlap", type=float, default=1.0)
    t.add_argument("--steps", default="2e6")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="gavel_run.pt")
    t.add_argument("--set", nargs="*", help="extra Config fields, e.g. lr=3e-4 topk=3")
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("eval", help="evaluate a checkpoint: performance matrix and routing metrics")
    e.add_argument("checkpoint")
    e.add_argument("--episodes", type=int, default=20)
    e.add_argument("--mechanisms", nargs="*", help="bid/rule[/commit], e.g. value/wta confidence/topk/0")
    e.add_argument("--json")
    e.set_defaults(fn=cmd_eval)

    r = sub.add_parser("analyze-log", help="specialization metrics from any router's CSV logs")
    r.add_argument("csv")
    r.add_argument("--task-col", default="task")
    r.add_argument("--agent-col", default="agent")
    r.add_argument("--score-col")
    r.add_argument("--json")
    r.set_defaults(fn=cmd_analyze_log)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
