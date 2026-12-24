"""Mean return of a uniformly random policy on every task (score normalisation floor)."""
import json
import os
import sys

import numpy as np

from gavel_rl.envs import make_suite

out = {}
for suite_name, n_ep in (("minigrid", 200), ("minatar", 100)):
    suite = make_suite(suite_name)
    res = {}
    for j, name in enumerate(suite.task_names):
        task = suite.make(j, 2024 + j)
        rng = np.random.default_rng(j)
        rets = []
        for _ in range(n_ep):
            task.reset()
            total, done = 0.0, False
            while not done:
                _, r, term, trunc = task.step(int(rng.integers(task.n_actions)))
                total += r
                done = term or trunc
            rets.append(total)
        res[name] = float(np.mean(rets))
    out[suite_name] = res
path = sys.argv[1] if len(sys.argv) > 1 else "results/random_policy.json"
os.makedirs(os.path.dirname(path), exist_ok=True)
json.dump(out, open(path, "w"), indent=1)
print(json.dumps(out, indent=1))
