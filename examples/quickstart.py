"""Train a 4-agent bidding ensemble on MiniGrid and inspect how it divides labour.

Runs in about 5 minutes on one CPU core.
"""
from gavel_rl.config import Config
from gavel_rl.envs import make_suite
from gavel_rl.evaluate import evaluate_mechanisms, performance_matrix
from gavel_rl.trainer import Mechanism, Trainer

cfg = Config(suite="minigrid", n_agents=4, bid="value", rule="wta", credit="winners",
             commit=0,             # one auction per episode
             total_steps=1_000_000, seed=0)
trainer = Trainer(cfg)
trainer.train(callback=lambda row: print(row["step"], [round(x, 2) for x in row["task_return"]]))

suite = make_suite("minigrid")
perf = performance_matrix(trainer.model, suite, n_episodes=20)      # P[task, agent]
mech = Mechanism("value", "wta", normalizer=trainer.mech.normalizer, commit=0)
report = evaluate_mechanisms(trainer.model, suite, [mech], n_episodes=20, perf=perf)
print(report["mechanisms"][mech.name])
