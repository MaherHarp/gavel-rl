"""Write a small *synthetic* routing log to show `gavel analyze-log`.

The rows imitate an LLM router that sends queries from four categories to three
models.  They are generated here for illustration only; they are not measurements.
"""
import csv
import sys

import numpy as np

rng = np.random.default_rng(0)
tasks = ["code", "math", "chat", "retrieval"]
models = ["model-a", "model-b", "model-c"]
quality = np.array([[0.9, 0.6, 0.5], [0.7, 0.9, 0.4], [0.8, 0.8, 0.8], [0.5, 0.6, 0.85]])  # P[task, model]
route = np.array([[0.8, 0.1, 0.1], [0.3, 0.6, 0.1], [0.4, 0.3, 0.3], [0.2, 0.2, 0.6]])       # router policy
path = sys.argv[1] if len(sys.argv) > 1 else "examples/router_log.csv"
with open(path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["task", "agent", "score"])
    for _ in range(4000):
        t = rng.integers(len(tasks))
        m = rng.choice(len(models), p=route[t])
        w.writerow([tasks[t], models[m], int(rng.random() < quality[t, m])])
print("wrote", path)
