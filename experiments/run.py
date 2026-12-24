"""Run one experiment spec: train, evaluate, optionally calibrate bids, write JSON.

A spec is a dict::

    {"id": "e2/minigrid/value-wta-winners-c0/s0",
     "config": {...Config fields...},
     "eval": [["value", "wta", 0], ...],      # extra (bid, rule, commit) mechanisms to evaluate
     "calibrate_steps": 0,                    # >0: value-head calibration phase, then re-evaluate
     "checkpoints": [0.5]}                    # fractions at which to evaluate all tasks (continual)
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time

import numpy as np
import torch

from gavel_rl.config import Config
from gavel_rl.evaluate import evaluate_mechanisms, performance_matrix, run_episodes
from gavel_rl.model import count_params
from gavel_rl.trainer import Mechanism, Trainer


def mechanisms_for(cfg: Config, extra, normalizers: dict) -> list[Mechanism]:
    mechs = [Mechanism(cfg.bid, cfg.rule, cfg.credit, cfg.topk, cfg.temperature, eps=0.0,
                       normalizer=normalizers.get(cfg.bid), commit=cfg.commit)]
    seen = {mechs[0].name}
    for bid, rule, commit in extra or []:
        m = Mechanism(bid, rule, cfg.credit, cfg.topk, cfg.temperature, eps=0.0,
                      normalizer=normalizers.get(bid) if bid == cfg.bid else None, commit=commit)
        if m.name not in seen:
            mechs.append(m)
            seen.add(m.name)
    return mechs


def run(spec: dict, out_dir: str) -> dict:
    t0 = time.time()
    cfg = Config.from_dict(spec["config"])
    out_path = os.path.join(out_dir, spec["id"].replace("/", "__") + ".json")
    tr = Trainer(cfg)
    suite = tr.suite
    n_ep = cfg.eval_episodes
    checkpoint_evals = []
    model_dir = os.path.join(os.path.dirname(out_dir), "models")
    model_path = os.path.join(model_dir, spec["id"].replace("/", "__") + ".pt")

    def on_checkpoint(trainer: Trainer, frac: float):
        mech = Mechanism(cfg.bid, cfg.rule, cfg.credit, cfg.topk, cfg.temperature, eps=0.0,
                         normalizer=trainer.mech.normalizer, commit=cfg.commit)
        rets = [float(np.mean(run_episodes(trainer.model, suite, j, n_ep, "auction", mech=mech,
                                           seed=4242 + j)["returns"])) for j in range(suite.n_tasks)]
        checkpoint_evals.append({"fraction": frac, "step": trainer.steps, "task_return": rets})

    if os.path.exists(model_path):  # resume: training finished earlier, only evaluation is missing
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        tr.model.load_state_dict(ckpt["model"])
        tr.mech.normalizer.load_state_dict(ckpt["normalizer"])
        history, checkpoint_evals[:] = ckpt["history"], ckpt["checkpoint_evals"]
        train_time = ckpt["train_seconds"]
    else:
        history = tr.train(checkpoints=tuple(spec.get("checkpoints", ())), on_checkpoint=on_checkpoint)
        train_time = time.time() - t0
        os.makedirs(model_dir, exist_ok=True)
        torch.save({**tr.state_dict(), "history": history, "checkpoint_evals": checkpoint_evals,
                    "train_seconds": train_time}, model_path + ".tmp")
        os.replace(model_path + ".tmp", model_path)

    perf = performance_matrix(tr.model, suite, n_ep)
    norms = {cfg.bid: tr.mech.normalizer}
    result = {"id": spec["id"], "config": cfg.to_dict(), "spec": spec, "history": history,
              "params": count_params(tr.model), "train_seconds": train_time,
              "checkpoint_evals": checkpoint_evals, "task_names": list(suite.task_names)}
    result["eval"] = evaluate_mechanisms(tr.model, suite, mechanisms_for(cfg, spec.get("eval"), norms), n_ep, perf=perf)

    if spec.get("calibrate_steps", 0) > 0:
        ccfg = copy.deepcopy(cfg)
        ccfg.total_steps = int(spec["calibrate_steps"])
        ccfg.trainable, ccfg.episode_assignment, ccfg.credit = "value_heads", "random", "winners"
        ccfg.overlap, ccfg.seed = 1.0, cfg.seed + 10_000
        ctr = Trainer(ccfg, model=tr.model)
        ctr.train()
        cal_mechs = [Mechanism("value", rule, cfg.credit, cfg.topk, cfg.temperature, eps=0.0, commit=commit)
                     for (_, rule, commit) in {("value", r, c) for (b, r, c) in (spec.get("eval") or []) if b == "value"}]
        cal_perf = performance_matrix(tr.model, suite, n_ep)  # policies are frozen; recomputed for exact pairing
        result["calibrated_eval"] = evaluate_mechanisms(tr.model, suite, cal_mechs, n_ep, perf=cal_perf)

    result["total_seconds"] = time.time() - t0
    os.makedirs(out_dir, exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, out_path)
    return result


if __name__ == "__main__":
    spec = json.loads(sys.argv[1])
    run(spec, sys.argv[2] if len(sys.argv) > 2 else "results/raw")
