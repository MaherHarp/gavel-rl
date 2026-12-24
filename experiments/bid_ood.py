"""E1 diagnostic: are specialists' bids higher on their own task than on others?

For every E1 checkpoint (separately trained specialists, before calibration),
collect states of each task under random control and record, per agent, the mean
confidence bid (1 - H/log|A|) and raw value bid.  Writes results/summary/bid_ood.json.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gavel_rl.envs import make_suite  # noqa: E402
from gavel_rl.evaluate import run_episodes  # noqa: E402
from gavel_rl.mechanism import policy_entropy  # noqa: E402
from gavel_rl.trainer import load_model  # noqa: E402

torch.set_num_threads(1)
out = {}
for path in sorted(glob.glob("results/models/e1__*.pt")):
    cfg, model, _ = load_model(path)
    suite = make_suite(cfg.suite, **dict(cfg.suite_kwargs))
    n_tasks = suite.n_tasks
    conf = np.zeros((n_tasks, cfg.n_agents))
    val = np.zeros((n_tasks, cfg.n_agents))
    conf_top_owner = np.zeros(n_tasks)
    val_top_owner = np.zeros(n_tasks)
    for t in range(n_tasks):
        r = run_episodes(model, suite, t, 16, mode="random", seed=4242, max_states=2000, commit=0)
        with torch.no_grad():
            logits, values, _ = model(torch.as_tensor(r["states"], dtype=torch.float32))
            c = (1 - policy_entropy(logits) / np.log(logits.shape[-1])).numpy()
            v = values.numpy()
        owner = t % cfg.n_agents
        conf[t] = c.mean(0)
        val[t] = v.mean(0)
        conf_top_owner[t] = float((c.argmax(1) == owner).mean())
        val_top_owner[t] = float((v.argmax(1) == owner).mean())
    out[os.path.basename(path)] = dict(suite=cfg.suite, conf=conf.tolist(), val=val.tolist(),
                                       conf_top_owner=conf_top_owner.tolist(), val_top_owner=val_top_owner.tolist())
    own = np.diag(conf).mean()
    other = conf[~np.eye(n_tasks, dtype=bool)].mean()
    print(os.path.basename(path), f"conf own {own:.3f} other {other:.3f}",
          "conf_top_owner", np.round(conf_top_owner, 2), "val_top_owner", np.round(val_top_owner, 2), flush=True)
os.makedirs("results/summary", exist_ok=True)
json.dump(out, open("results/summary/bid_ood.json", "w"), indent=1)
