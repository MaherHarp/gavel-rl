"""Experiment definitions and a parallel sweep driver.

    python experiments/sweep.py list                 # count specs per experiment
    python experiments/sweep.py run e1 e2 --workers 12
    python experiments/sweep.py run all --workers 12

Finished runs (JSON present in results/raw) are skipped, so sweeps can be
interrupted and resumed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "results", "raw")

SUITES = {
    "minigrid": dict(total_steps=1_500_000, eval_episodes=30, seeds=5),
    "minatar": dict(total_steps=3_000_000, eval_episodes=30, seeds=3),
}

ZERO_SHOT = [[b, r, c] for b in ("value", "confidence", "random") for r in ("wta", "proportional", "topk")
             for c in (1, 0)]


def base(suite: str, seed: int, **kw) -> dict:
    s = SUITES[suite]
    cfg = dict(suite=suite, total_steps=s["total_steps"], eval_episodes=s["eval_episodes"], seed=seed,
               n_agents=4, commit=0, overlap=1.0, bid="value", rule="wta", credit="winners")
    cfg.update(kw)
    return cfg


def slug(cfg: dict) -> str:
    if cfg["n_agents"] == 1:
        return "single" + ("-wide" if cfg.get("head_hidden", 64) != (16 if cfg.get("feat_dim") == 32 else 64) else "")
    c = cfg["commit"]
    return f"{cfg['bid']}-{cfg['rule']}-{cfg['credit']}-c{c if c else 'ep'}"


def spec(exp: str, cfg: dict, extra: str = "", **kw) -> dict:
    sid = f"{exp}/{cfg['suite']}/{slug(cfg)}{extra}/s{cfg['seed']}"
    return dict(id=sid, config=cfg, **kw)


def wide_hidden(suite: str) -> int:
    from gavel_rl.envs import VecEnv, make_suite
    from gavel_rl.model import matched_head_hidden
    env = VecEnv(make_suite(suite), 1, 0)
    return matched_head_hidden(env.obs_shape, env.n_actions, 4)


def e1(suites=("minigrid", "minatar")):
    """Separate training (overlap 0), then zero-shot auctions and bid calibration."""
    out = []
    for suite in suites:
        for seed in range(SUITES[suite]["seeds"]):
            cfg = base(suite, seed, overlap=0.0)
            out.append(spec("e1", cfg, eval=ZERO_SHOT, calibrate_steps=cfg["total_steps"] // 10))
    return out


def e2_configs(suite: str, seed: int) -> list[dict]:
    cfgs = []
    for bid in ("value", "confidence", "random"):
        for rule in ("wta", "proportional", "topk"):
            for credit in ("all", "winners"):
                cfgs.append(base(suite, seed, bid=bid, rule=rule, credit=credit))
    for rule in ("proportional", "topk"):
        for credit in ("all", "winners"):
            cfgs.append(base(suite, seed, bid="gate", rule=rule, credit=credit))
    for bid in ("value", "confidence", "gate"):
        for rule in ("proportional", "topk"):
            cfgs.append(base(suite, seed, bid=bid, rule=rule, credit="responsibility"))
    # Shared credit with truncated importance weights (SEAC-style), the fair version of "all".
    for bid in ("value", "confidence", "random"):
        for rule in ("wta", "proportional", "topk"):
            cfgs.append(base(suite, seed, bid=bid, rule=rule, credit="importance"))
    for rule in ("proportional", "topk"):
        cfgs.append(base(suite, seed, bid="gate", rule=rule, credit="importance"))
    cfgs.append(base(suite, seed, n_agents=1))
    cfgs.append(base(suite, seed, n_agents=1, head_hidden=wide_hidden(suite)))
    return cfgs


def e2(suites=("minigrid", "minatar")):
    """Joint training on fully overlapping tasks: bid x rule x credit factorial plus baselines."""
    return [spec("e2", c) for suite in suites for seed in range(SUITES[suite]["seeds"])
            for c in e2_configs(suite, seed)]


def e3(suite="minigrid"):
    """Commitment: how often the auction is re-run."""
    out = []
    mechs = [("value", "wta", "winners"), ("confidence", "wta", "winners"), ("gate", "proportional", "winners"),
             ("random", "wta", "winners")]
    for seed in range(SUITES[suite]["seeds"]):
        for bid, rule, credit in mechs:
            for commit in (1, 4, 16):  # commit 0 (episode) comes from e2
                out.append(spec("e3", base(suite, seed, bid=bid, rule=rule, credit=credit, commit=commit)))
    return out


def e4(suite="minigrid"):
    """Task overlap rho between separate (0) and fully shared (1) training."""
    out = []
    for seed in range(SUITES[suite]["seeds"]):
        for credit in ("winners", "all"):
            for rho in (0.0, 0.25, 0.5, 0.75):
                if rho == 0.0 and credit == "winners":
                    continue  # this is e1
                cfg = base(suite, seed, overlap=rho, credit=credit)
                out.append(spec("e4", cfg, extra=f"-rho{rho}"))
    return out


def e5(suite="minigrid"):
    """Continual learning: tasks {0,1} for the first half, {2,3} for the second."""
    sched = [[0.0, [0, 1]], [0.5, [2, 3]]]
    out = []
    wide = wide_hidden(suite)
    for seed in range(SUITES[suite]["seeds"]):
        cfgs = [base(suite, seed, n_agents=1), base(suite, seed, n_agents=1, head_hidden=wide)]
        for bid, rule, credit in [("value", "wta", "winners"), ("value", "wta", "all"),
                                  ("confidence", "wta", "winners"), ("gate", "proportional", "winners"),
                                  ("gate", "proportional", "all"), ("random", "wta", "winners"),
                                  ("value", "wta", "importance"), ("gate", "proportional", "responsibility")]:
            cfgs.append(base(suite, seed, bid=bid, rule=rule, credit=credit))
        for c in cfgs:
            c["schedule"] = sched
            out.append(spec("e5", c, checkpoints=[0.5]))
    return out


def e6(suite="minigrid"):
    """Capacity pressure: a small torso (32 features) and small heads (16 units)."""
    from gavel_rl.envs import VecEnv, make_suite
    from gavel_rl.model import matched_head_hidden
    env = VecEnv(make_suite(suite), 1, 0)
    small = dict(feat_dim=32, head_hidden=16)
    wide = matched_head_hidden(env.obs_shape, env.n_actions, 4, feat_dim=32, head_hidden=16)
    out = []
    for seed in range(SUITES[suite]["seeds"]):
        cfgs = [base(suite, seed, n_agents=1, **small), base(suite, seed, n_agents=1, feat_dim=32, head_hidden=wide)]
        for bid, rule, credit in [("value", "wta", "winners"), ("confidence", "wta", "winners"),
                                  ("random", "wta", "winners"), ("value", "proportional", "responsibility"),
                                  ("gate", "proportional", "responsibility"), ("value", "wta", "importance"),
                                  ("gate", "proportional", "winners"), ("value", "proportional", "importance")]:
            cfgs.append(base(suite, seed, bid=bid, rule=rule, credit=credit, **small))
        for c in cfgs:
            out.append(spec("e6", c))
    return out


EXPERIMENTS = {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6}


def path_for(s: dict) -> str:
    return os.path.join(RAW, s["id"].replace("/", "__") + ".json")


def _run_one(s: dict) -> tuple[str, float, str]:
    t = time.time()
    log_dir = os.path.join(ROOT, "results", "logs")
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, s["id"].replace("/", "__") + ".log"), "w") as log:
        r = subprocess.run([sys.executable, os.path.join(HERE, "run.py"), json.dumps(s), RAW],
                           stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": "1"})
    return s["id"], time.time() - t, "ok" if r.returncode == 0 else f"FAILED ({r.returncode})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["list", "run"])
    p.add_argument("exps", nargs="*", default=["all"])
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--suite", default=None, help="restrict to one suite")
    a = p.parse_args()
    names = list(EXPERIMENTS) if a.exps in (["all"], []) else a.exps
    specs = []
    for n in names:
        specs.extend(EXPERIMENTS[n]())
    if a.suite:
        specs = [s for s in specs if s["config"]["suite"] == a.suite]
    todo = [s for s in specs if not os.path.exists(path_for(s))]
    if a.cmd == "list":
        from collections import Counter
        print(Counter(s["id"].split("/")[0] + "/" + s["config"]["suite"] for s in specs))
        print(f"{len(specs)} specs, {len(todo)} to run")
        return
    # MinAtar runs are the longest: start them first so the pool drains evenly.
    todo.sort(key=lambda s: (s["config"]["suite"] != "minatar", s["id"]))
    print(f"running {len(todo)} of {len(specs)} specs with {a.workers} workers", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:  # threads only wait on run.py subprocesses
        futs = [ex.submit(_run_one, s) for s in todo]
        for i, f in enumerate(as_completed(futs), 1):
            sid, dt, status = f.result()
            print(f"[{i}/{len(todo)}] {status} {sid} {dt / 60:.1f} min (elapsed {(time.time() - t0) / 3600:.2f} h)",
                  flush=True)


if __name__ == "__main__":
    main()
