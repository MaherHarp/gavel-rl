<div align="center">

# gavel-rl

**Who should be in control? Auction-based control allocation for modular reinforcement learning.**

[![tests](https://github.com/MaherHarp/gavel-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/MaherHarp/gavel-rl/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![runs on CPU](https://img.shields.io/badge/hardware-CPU%20only-lightgrey)](#install)

<img src="docs/assets/demo.gif" alt="Four specialist agents bid for control of one MiniGrid agent; the winner plays the episode" width="820">

<sub>Four agents, each trained on a different MiniGrid task, share one body. At the start of every episode they bid
their value estimate; the highest bidder takes control. The task label is never shown to them.
Regenerate with <a href="examples/render_demo.py"><code>examples/render_demo.py</code></a>.</sub>

</div>

---

Many systems split work among several learned components and need a mechanism that decides **which one
acts**: mixture-of-experts layers, LLM routers, robot skill libraries, ensembles of RL agents. Whether
those components end up *dividing labour* or just *duplicating each other* depends on that mechanism,
yet it is rarely studied on its own.

`gavel-rl` makes the mechanism the object of study. An ensemble of reinforcement-learning agents shares
one body; at each decision point every agent proposes an action and submits a **bid**, an **auction rule**
decides who acts, a **credit rule** decides who learns from the result, and a **commitment horizon**
decides how long the winner keeps control. Every piece can be swapped independently while the network,
optimiser and training budget stay fixed.

- **A controlled mechanism space.** 4 bid schemes × 3 auction rules × 4 credit rules × any commitment
  horizon × any amount of task overlap, all on top of one PPO implementation.
- **Router-agnostic specialization metrics.** Routing mutual information, effective number of experts,
  complementarity, routing accuracy and efficiency, policy divergence. They take plain arrays, so they work on
  logs from *any* router, not just this library.
- **Experiments that run on a laptop.** MiniGrid and MinAtar, CPU only, no ROMs. The full 481-run study takes
  about 8 hours on a 14-core laptop.

## Install

```bash
git clone https://github.com/MaherHarp/gavel-rl.git && cd gavel-rl
python -m venv .venv && source .venv/bin/activate        # Python >= 3.10
pip install -e ".[analysis,dev]"
pytest -q                                                # 40 tests, about 10 seconds
```

## Ten-second tour

The `conflict` suite is a tiny diagnostic whose four tasks reward incompatible action sequences, so one
policy cannot solve them all. Train a four-agent ensemble with value bids, a winner-take-all auction
and winner-only credit:

```bash
gavel train --suite conflict --bid value --rule wta --credit winners --steps 2e5 --out conflict.pt
gavel eval conflict.pt --mechanisms value/wta random/wta
```

```text
performance matrix P[task, agent] (each agent forced to control alone):
               conflict0    8.00    0.00    0.00    0.00
               conflict1    0.00    0.60    0.00    8.00
               conflict2    0.00    8.00    0.00    0.00
               conflict3    0.00    0.00    8.00    0.00
  random routing  0.112   oracle routing 8.000

[value/wta/cep] mean return 7.300
              routing_mi 0.843
        routing_accuracy 0.945
      routing_efficiency 0.906
    specialization_index 0.977

[random/wta/cep] mean return 0.238
              routing_mi 0.035
        routing_accuracy 0.219
```

Each agent has taken ownership of exactly one task (the permuted diagonal in the performance matrix), and the
auction routes each task to its owner 95% of the time without ever being told which task it is facing.
Random allocation over the same agents scores near zero.

## Python API

```python
from gavel_rl.config import Config
from gavel_rl.trainer import Trainer, Mechanism
from gavel_rl.evaluate import performance_matrix, evaluate_mechanisms

cfg = Config(suite="minigrid", n_agents=4,
             bid="value", rule="wta", credit="winners",
             commit=0,                     # 0 = one auction per episode, k = every k steps
             total_steps=1_500_000)
tr = Trainer(cfg)
tr.train(callback=lambda row: print(row["step"], row["task_return"]))

perf = performance_matrix(tr.model, tr.suite, n_episodes=20)        # P[task, agent]
mech = Mechanism("value", "wta", normalizer=tr.mech.normalizer, commit=0)
print(evaluate_mechanisms(tr.model, tr.suite, [mech], 20, perf=perf)["mechanisms"])
```

See [`examples/quickstart.py`](examples/quickstart.py) for a complete script.

## The mechanism space

| Component | Options | `Config` field |
|---|---|---|
| **Bid** | `value`: the agent's own critic V<sub>i</sub>(s)  ·  `confidence`: 1 − normalised policy entropy  ·  `random`: control baseline  ·  `gate`: a learned mixture-of-experts router | `bid` |
| **Auction rule** | `wta`: winner takes all  ·  `proportional`: softmax over bids  ·  `topk`: control split among the K highest bidders | `rule`, `topk`, `temperature` |
| **Credit rule** | `all`: every agent learns from every transition  ·  `winners`: only auction winners learn  ·  `responsibility`: posterior w<sub>i</sub>π<sub>i</sub>(a) / Σ<sub>j</sub> w<sub>j</sub>π<sub>j</sub>(a)  ·  `importance`: shared credit with truncated importance weights min(1, π<sub>i</sub>(a)/π<sub>c</sub>(a)) | `credit` |
| **Commitment** | auction every step (`1`), every k steps (`k`), or once per episode (`0`) | `commit` |
| **Task overlap** | `0`: each agent trains only on its own task  ·  `1`: every agent competes on every task | `overlap` |
| **Extras** | auction exploration, Switch-style load balancing for the gate, continual task schedules, value-head bid calibration, dual-clip PPO | `auction_eps`, `balance_coef`, `schedule`, `trainable`, `dual_clip` |

**Task suites.** `minigrid`: DoorKey-5x5, LavaGapS5, Unlock, SimpleCrossingS9N1 (two key-and-door tasks,
two hazard-navigation tasks). `minatar`: Breakout, Freeway, Space Invaders, Asterix in a shared
observation space. `conflict`: the synthetic diagnostic above, which trains in seconds.

## What we found

The accompanying study trains 481 ensembles across these mechanisms. The short version:

<img src="docs/assets/credit_assignment.png" alt="Normalised return for every bid, auction rule and credit rule on MiniGrid and MinAtar" width="760">

1. **Credit assignment matters most.** Updating every agent on every transition (blue) collapses all agents to
   deterministic, near-random behaviour under every bid and auction rule we tried: 0.09 normalised return on
   MinAtar versus 0.66 for responsibility credit. Clipped PPO updates on actions an agent would not have taken keep
   pushing those actions' log-probabilities down, without limit. Truncated importance weights fix it (0.67).
2. **How long a winner holds control matters as much as how it is chosen.** A value-bid auction re-run at every
   step fragments the state space among agents and fails (0.07); the same auction held for the episode reaches
   the ceiling (0.98). Random per-step switching is harmless (0.99). The problem is *competitive* switching.
3. **Bids are only as good as their calibration.** Specialists cannot judge tasks they have never seen. A short
   phase that trains only the value heads on mixed episodes raises value-bid routing efficiency on MinAtar
   from 0.59 to 0.76 (0 = random routing, 1 = oracle).
4. **Specialization is fragile.** Agents trained on separate tasks become complementary, but 25% task overlap is
   enough to turn them back into interchangeable generalists (complementarity 0.24 → 0.01).
5. **Policy divergence is not specialization.** Across conditions, how *different* the agents' policies are is
   negatively correlated with return (Spearman −0.92 on MiniGrid), because collapsed agents differ arbitrarily.
   Complementarity, by contrast, correlates positively. Measure that instead.

All numbers, with 95% bootstrap intervals, are in [`results/summary/numbers.json`](results/summary/numbers.json);
every figure is in [`results/summary/`](results/summary).

## Analyse any router's logs

The metrics do not care where the routing decisions came from. Given a CSV with one row per routed request,
`gavel analyze-log` reports whether routing depends on the task, whether load has collapsed onto a few experts,
whether the experts are complementary at all, and how often the router picks the best one:

```bash
python examples/make_example_log.py        # a small synthetic LLM-router log
gavel analyze-log examples/router_log.csv --task-col task --agent-col agent --score-col score
```

```text
allocation share [task x agent]:
                         model-a  model-b  model-c
                    chat     0.40     0.29     0.31
                    code     0.80     0.10     0.10
                    math     0.32     0.59     0.09
               retrieval     0.20     0.19     0.60

              routing_mi 0.132
        effective_agents 2.935
         complementarity 0.145
        routing_accuracy 0.597
```

Or call the metrics directly:

```python
from gavel_rl.metrics import specialization_report
specialization_report(alloc, perf)   # alloc[task, expert] counts, perf[task, expert] scores
```

Scores in a deployed router's log exist only for the (task, expert) pairs the router actually chose, so they are
observational estimates. Forced evaluation, as `gavel eval` does for RL agents, gives the unbiased matrix.

## Reproducing the experiments

| | Question | Runs |
|---|---|---|
| **E1** | Separate training: can specialists bid for the tasks they know? Bid calibration. | MiniGrid, MinAtar |
| **E2** | Full factorial of bids × auction rules × credit rules, plus single-agent baselines | MiniGrid (5 seeds), MinAtar (3 seeds) |
| **E3** | Commitment horizon: 1, 4, 16 steps or the whole episode | MiniGrid |
| **E4** | Task overlap from 0 to 1 | MiniGrid |
| **E5** | Continual learning: the task set switches halfway through training | MiniGrid |

```bash
python experiments/random_baseline.py                   # random-policy floor used to normalise scores
python experiments/sweep.py run e1 e2 e3 e4 e5 --workers 12   # 481 runs, about 8 h on a 14-core CPU; resumable
python experiments/analyze.py                           # figures, tables and results/summary/numbers.json
```

Finished runs are skipped on restart, and trained models are saved before evaluation, so an interrupted
sweep only repeats what is missing (`experiments/stop_sweep.sh` stops one cleanly). To skip training, use the
per-run results attached to the [v0.1.0 release](https://github.com/MaherHarp/gavel-rl/releases/tag/v0.1.0):

```bash
gh release download v0.1.0 --repo MaherHarp/gavel-rl     # or download the .tar.gz from the release page
tar -xzf gavel-rl-v0.1.0-raw-results.tar.gz -C results     # creates results/raw/ (481 runs)
python experiments/analyze.py
```

To regenerate the demo at the top of this page from an E1 checkpoint:

```bash
python examples/render_demo.py results/models/e1__minigrid__value-wta-winners-cep__s0.pt \
    --calibrate 150000 --out docs/assets/demo.gif
```

## Repository layout

```text
src/gavel_rl/
  mechanism.py   bids, auction rules, credit rules (batched torch, no loops over agents)
  trainer.py     auction-PPO: rollouts under an auction, per-agent credit-weighted PPO updates
  model.py       shared torso with N agent heads (policy + value) and a learned gate
  envs.py        MiniGrid, MinAtar and conflict suites in a common observation space
  evaluate.py    forced-control performance matrix and mechanism evaluation
  metrics.py     router-agnostic specialization metrics and bootstrap statistics
  cli.py         gavel train | eval | analyze-log
experiments/     one run (run.py), the sweep (sweep.py), figures and tables (analyze.py)
examples/        quickstart, demo renderer, router-log example
results/         summary tables, figures and numbers from the study
tests/           unit and integration tests
```

## Citation

If you use `gavel-rl`, please cite:

```bibtex
@misc{harp2026control,
  title  = {Who Should Be in Control? Bidding, Auctions and Credit Assignment
            for Specialization in Modular Reinforcement Learning},
  author = {Harp, Maher},
  year   = {2026},
  howpublished = {\url{https://github.com/MaherHarp/gavel-rl}}
}
```

## License

[MIT](LICENSE) © 2026 Maher Harp
