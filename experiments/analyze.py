"""Aggregate sweep results into tables, figures and a numbers file for the paper.

    python experiments/analyze.py            # reads results/raw, writes results/summary, paper/figures, paper/tables

Primary score, per task: (R - R_random_policy) / (R_best - R_random_policy), where R_best is
the best condition mean in the factorial experiment (E2) on that task.  0 = uniformly random
actions, 1 = the best configuration we trained; tasks are weighted equally and no single task
can dominate.  A secondary score normalises by single-agent PPO instead (score_ppo).  A run's
score is the mean over tasks; uncertainty is a 95% percentile bootstrap over seeds.
"""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gavel_rl.metrics import bootstrap_ci, prob_improvement  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("GAVEL_RAW", os.path.join(ROOT, "results", "raw"))
SUM = os.path.join(ROOT, "results", "summary")
FIG = os.path.join(ROOT, "paper", "figures")
TAB = os.path.join(ROOT, "paper", "tables")

# Validated categorical slots (light mode), used in fixed order; colour follows the entity.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CREDIT_COLOR = {"all": C[0], "winners": C[1], "responsibility": C[2], "importance": C[3]}
CREDIT_LABEL = {"all": "all agents", "winners": "winners only", "responsibility": "responsibility",
                "importance": "all, importance-weighted"}
CREDITS = ["all", "importance", "winners", "responsibility"]
SUITE_LABEL = {"minigrid": "MiniGrid", "minatar": "MinAtar"}
BIDS = ["value", "confidence", "random", "gate"]
RULES = ["wta", "proportional", "topk"]
RULE_LABEL = {"wta": "WTA", "proportional": "proportional", "topk": "top-2"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_runs() -> list[dict]:
    runs = []
    for f in sorted(glob.glob(os.path.join(RAW, "*.json"))):
        with open(f) as fh:
            runs.append(json.load(fh))
    return runs


def main_mech(run: dict) -> dict:
    return next(iter(run["eval"]["mechanisms"].values()))


def references(runs, random_policy) -> dict:
    """Per suite: (random-policy return, best E2 condition mean, single-PPO mean), per task."""
    ref = {}
    for suite in ("minigrid", "minatar"):
        by_cond = defaultdict(list)
        for r in runs:
            if r["id"].startswith(f"e2/{suite}/"):
                by_cond[r["id"].split("/")[2]].append(main_mech(r)["task_return"])
        if "single" not in by_cond:
            continue
        best = np.max([np.mean(v, axis=0) for v in by_cond.values()], axis=0)
        ref[suite] = (np.array(list(random_policy[suite].values())), best, np.mean(by_cond["single"], axis=0))
    return ref


def normalise(ret, suite, ref, kind: str = "best") -> np.ndarray:
    lo, best, ppo = ref[suite]
    hi = best if kind == "best" else ppo
    return (np.asarray(ret, float) - lo) / (hi - lo)


def table(runs, ref) -> pd.DataFrame:
    rows = []
    for r in runs:
        cfg, suite = r["config"], r["config"]["suite"]
        if suite not in ref:
            continue
        m = main_mech(r)
        ev = r["eval"]
        exp, _, slug, *_rest = r["id"].split("/")
        norm = normalise(m["task_return"], suite, ref)
        hist = r["history"]
        row = dict(id=r["id"], exp=exp, suite=suite, slug=slug, seed=cfg["seed"], bid=cfg["bid"], rule=cfg["rule"],
                   credit=cfg["credit"], commit=cfg["commit"], overlap=cfg["overlap"], n_agents=cfg["n_agents"],
                   wide=slug == "single-wide", score=float(norm.mean()),
                   score_ppo=float(normalise(m["task_return"], suite, ref, "ppo").mean()),
                   oracle=float(normalise(ev["oracle_routing"], suite, ref).mean()),
                   random_routing=float(normalise(ev["random_routing"], suite, ref).mean()),
                   best_single=float(normalise(np.array(ev["perf"]).T, suite, ref).mean(1).max()),
                   routing_mi=m.get("routing_mi", np.nan), effective_agents=m.get("effective_agents", np.nan),
                   routing_accuracy=m.get("routing_accuracy", np.nan),
                   routing_efficiency=m.get("routing_efficiency", np.nan),
                   specialization_index=m.get("specialization_index", np.nan),
                   policy_divergence=ev.get("policy_divergence", np.nan),
                   final_entropy=float(ev.get("policy_entropy", np.nan)),
                   train_minutes=r["train_seconds"] / 60, params=r["params"])
        row["complementarity"] = row["oracle"] - row["best_single"]
        for j, v in enumerate(norm):
            row[f"task{j}"] = float(v)
        rows.append(row)
    return pd.DataFrame(rows)


def ci(x) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    if len(x) == 1:
        return (float(x[0]),) * 3
    return bootstrap_ci(x)


def fmt(m, lo, hi, d=2) -> str:
    if not np.isfinite(m):
        return "--"
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(SUM, name + ".png"), dpi=180)
    plt.close(fig)


def mech_rows(df):
    out = []
    for bid in BIDS:
        for rule in RULES:
            if bid == "gate" and rule == "wta":
                continue
            if ((df.bid == bid) & (df.rule == rule) & (df.n_agents > 1)).any():
                out.append((bid, rule))
    return out


def fig_e2(df, numbers):
    d2 = df[df.exp == "e2"]
    suites = [s for s in ("minigrid", "minatar") if (d2.suite == s).any()]
    if not suites:
        return
    rows = mech_rows(d2)
    fig, axes = plt.subplots(1, len(suites), figsize=(3.3 * len(suites), 0.27 * len(rows) + 1.0), sharey=True,
                             squeeze=False)
    for ax, suite in zip(axes[0], suites):
        ds = d2[d2.suite == suite]
        for sel, ls in [(~ds.wide, "-"), (ds.wide, ":")]:
            x = ds[(ds.n_agents == 1) & sel].score
            if len(x):
                m, lo, hi = ci(x)
                ax.axvspan(lo, hi, color="#f2f2f2", lw=0, zorder=0)
                ax.axvline(m, color=INK2, lw=1, ls=ls)
        for k, credit in enumerate(CREDITS):
            for i, (bid, rule) in enumerate(rows):
                x = ds[(ds.bid == bid) & (ds.rule == rule) & (ds.credit == credit) & (ds.n_agents > 1)].score
                if not len(x):
                    continue
                m, lo, hi = ci(x)
                y = i + (k - 1.5) * 0.19
                ax.plot([lo, hi], [y, y], color=CREDIT_COLOR[credit], lw=1.2, solid_capstyle="round")
                ax.plot(m, y, "o", ms=4.5, color=CREDIT_COLOR[credit], mec="white", mew=0.8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{b} / {RULE_LABEL[r]}" for b, r in rows])
        ax.set_ylim(len(rows) - 0.5, -0.6)
        ax.set_title(SUITE_LABEL[suite], loc="left", fontweight="bold")
        ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], marker="o", color=CREDIT_COLOR[c], lw=1.2, ms=4.5, mec="white", label=CREDIT_LABEL[c])
               for c in CREDITS]
    handles += [plt.Line2D([], [], color=INK2, lw=1, label="single PPO"),
                plt.Line2D([], [], color=INK2, lw=1, ls=":", label="single PPO, matched size")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.10))
    fig.supxlabel("normalised return (0 = random policy, 1 = best condition)", fontsize=8, y=-0.02)
    fig.tight_layout()
    save(fig, "e2_returns")


def fig_specialisation(df):
    d2 = df[(df.exp == "e2") & (df.n_agents > 1)]
    suites = [s for s in ("minigrid", "minatar") if (d2.suite == s).any()]
    if not suites:
        return
    metrics = [("routing_mi", "routing MI"), ("policy_divergence", "policy divergence"),
               ("complementarity", "complementarity"), ("effective_agents", "effective agents")]
    fig, axes = plt.subplots(len(suites), len(metrics), figsize=(7.0, 1.75 * len(suites)), squeeze=False)
    for r, suite in enumerate(suites):
        ds = d2[d2.suite == suite]
        for c, (col, label) in enumerate(metrics):
            ax = axes[r, c]
            for k, credit in enumerate(CREDITS):
                dc = ds[ds.credit == credit]
                if not len(dc):
                    continue
                per_mech = dc.groupby(["bid", "rule"])[col].mean()
                jitter = np.linspace(-0.18, 0.18, len(per_mech)) if len(per_mech) > 1 else [0]
                ax.scatter(k + np.asarray(jitter), per_mech.values, s=9, color=CREDIT_COLOR[credit], alpha=0.55, lw=0)
                m, lo, hi = ci(dc.groupby("seed")[col].mean())
                ax.plot([k, k], [lo, hi], color=INK, lw=1.2)
                ax.plot(k, m, "D", ms=4.5, color=CREDIT_COLOR[credit], mec=INK, mew=0.8)
            ax.set_xticks(range(4))
            ax.set_xticklabels(["all", "all-IS", "win.", "resp."])
            ax.set_xlim(-0.5, 3.5)
            ax.grid(axis="x", visible=False)
            if r == 0:
                ax.set_title(label, fontsize=7.2)
            if c == 0:
                ax.set_ylabel(SUITE_LABEL[suite], fontweight="bold")
    fig.tight_layout(w_pad=1.2)
    save(fig, "e2_specialisation")


def fig_commit(df, numbers):
    d = df[(df.suite == "minigrid") & (df.overlap == 1.0) & (df.n_agents > 1) & (df.exp.isin(["e2", "e3"]))]
    mechs = [("value", "wta", "winners"), ("confidence", "wta", "winners"), ("gate", "proportional", "winners"),
             ("random", "wta", "winners")]
    commits = [1, 4, 16, 0]
    if not (d.exp == "e3").any():
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.2))
    for col, ax, ylabel in [("score", axes[0], "normalised return"), ("routing_mi", axes[1], "routing MI")]:
        for k, (bid, rule, credit) in enumerate(mechs):
            ms, los, his = [], [], []
            for c in commits:
                x = d[(d.bid == bid) & (d.rule == rule) & (d.credit == credit) & (d.commit == c)][col]
                m, lo, hi = ci(x)
                ms.append(m), los.append(lo), his.append(hi)
            xs = np.arange(len(commits))
            ax.fill_between(xs, los, his, color=C[k], alpha=0.15, lw=0)
            ax.plot(xs, ms, color=C[k], marker="o", ms=4, mec="white", mew=0.8)
            ax.lines[-1].set_label(f"{bid} / {RULE_LABEL[rule]}")
            if ax is axes[0]:
                numbers[f"commit_{bid}_{rule}"] = {str(c): m for c, m in zip(commits, ms)}
        ax.set_xticks(range(len(commits)))
        ax.set_xticklabels(["every step", "4 steps", "16 steps", "episode"])
        ax.set_xlabel("auction held for")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.10),
               title="bid / auction rule (winner credit)", title_fontsize=7)
    save(fig, "e3_commitment")


def fig_overlap(df, numbers):
    d = df[(df.suite == "minigrid") & (df.bid == "value") & (df.rule == "wta") & (df.commit == 0) & (df.n_agents > 1)
           & (df.exp.isin(["e1", "e2", "e4"]))]
    if not (d.exp == "e4").any():
        return
    rhos = [0.0, 0.25, 0.5, 0.75, 1.0]
    metrics = [("score", "normalised return"), ("complementarity", "complementarity"),
               ("routing_mi", "routing MI"), ("policy_divergence", "policy divergence")]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9))
    for ax, (col, label) in zip(axes, metrics):
        for credit in ("all", "winners"):
            ms, los, his = [], [], []
            for rho in rhos:
                m, lo, hi = ci(d[(d.credit == credit) & (np.isclose(d.overlap, rho))][col])
                ms.append(m), los.append(lo), his.append(hi)
            ax.fill_between(rhos, los, his, color=CREDIT_COLOR[credit], alpha=0.15, lw=0)
            ax.plot(rhos, ms, color=CREDIT_COLOR[credit], marker="o", ms=3.5, mec="white", mew=0.6,
                    label=CREDIT_LABEL[credit])
            numbers[f"overlap_{credit}_{col}"] = dict(zip(map(str, rhos), ms))
        ax.set_title(label, fontsize=7.5)
        ax.set_xlabel(r"task overlap $\rho$")
        ax.set_xticks([0, 0.5, 1])
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout(w_pad=1.0)
    save(fig, "e4_overlap")


def fig_continual(runs, ref, numbers):
    rows = []
    for r in runs:
        if not r["id"].startswith("e5/"):
            continue
        cfg = r["config"]
        mid = normalise(r["checkpoint_evals"][0]["task_return"], cfg["suite"], ref) if r["checkpoint_evals"] else None
        end = normalise(main_mech(r)["task_return"], cfg["suite"], ref)
        slug = r["id"].split("/")[2]
        # reuse: share of phase-1 auctions (at the end) won by the agent that wins most phase-2 auctions
        A = np.asarray(main_mech(r)["alloc"], dtype=float)
        reuse = A[:2, A[2:].sum(0).argmax()].sum() / A[:2].sum() if A[:2].sum() > 0 else np.nan
        rows.append(dict(slug=slug, seed=cfg["seed"], old_mid=mid[:2].mean(), old_end=end[:2].mean(),
                         new_end=end[2:].mean(), forgetting=mid[:2].mean() - end[:2].mean(), reuse=reuse))
    if not rows:
        return
    d = pd.DataFrame(rows)
    order = d.groupby("slug").forgetting.mean().sort_values().index.tolist()
    d.to_csv(os.path.join(SUM, "e5_continual.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 0.26 * len(order) + 0.9), sharey=True)
    for i, s in enumerate(order):
        ds = d[d.slug == s]
        mm, _, _ = ci(ds.old_mid)
        me, _, _ = ci(ds.old_end)
        axes[0].plot([mm, me], [i, i], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        axes[0].plot(mm, i, "o", color="white", ms=5, mec=INK, mew=1.0, zorder=3)
        axes[0].plot(me, i, "o", color=INK, ms=5, mec="white", mew=0.8, zorder=2)
        m, lo, hi = ci(ds.new_end)
        axes[1].plot([lo, hi], [i, i], color=INK, lw=1.2)
        axes[1].plot(m, i, "o", color=INK, ms=5, mec="white", mew=0.8)
        numbers[f"continual_{s}"] = dict(old_mid=mm, old_end=me, new_end=m, forgetting=float(ds.forgetting.mean()),
                                         forgetting_ci=ci(ds.forgetting), reuse=float(ds.reuse.mean()))
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([s.replace("-cep", "").replace("-", " / ") for s in order])
    axes[0].set_ylim(len(order) - 0.5, -0.8)
    axes[0].set_xlabel("phase-1 tasks, normalised return")
    fig.legend(handles=[plt.Line2D([], [], marker="o", lw=0, color="white", mec=INK, label="end of phase 1"),
                        plt.Line2D([], [], marker="o", lw=0, color=INK, mec="white", label="end of phase 2")],
               frameon=False, loc="upper center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.3, 1.06))
    axes[1].set_xlabel("phase-2 tasks, normalised return (end)")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, "e5_continual")


def fig_zero_shot(runs, ref, numbers):
    rows = []
    for r in runs:
        if not r["id"].startswith("e1/"):
            continue
        suite = r["config"]["suite"]
        for tag, ev in (("raw", r["eval"]), ("calibrated", r.get("calibrated_eval"))):
            if not ev:
                continue
            for name, m in ev["mechanisms"].items():
                parts = name.split("/")
                rows.append(dict(suite=suite, seed=r["config"]["seed"], bid=parts[0], rule=parts[1],
                                 commit="episode" if len(parts) > 2 else "step", tag=tag,
                                 score=float(normalise(m["task_return"], suite, ref).mean()),
                                 oracle=float(normalise(ev["oracle_routing"], suite, ref).mean()),
                                 random_routing=float(normalise(m.get("random_routing", ev["random_routing"]), suite, ref).mean()),
                                 routing_accuracy=m["routing_accuracy"], routing_efficiency=m["routing_efficiency"]))
    if not rows:
        return
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(SUM, "e1_zero_shot.csv"), index=False)
    suites = [s for s in ("minigrid", "minatar") if (d.suite == s).any()]
    combos = [(b, r) for b in ("value", "confidence", "random") for r in RULES]
    series = [("raw", "step", C[0], "per-step auction"), ("raw", "episode", C[1], "per-episode auction"),
              ("calibrated", "episode", C[2], "per-episode, calibrated values")]
    fig, axes = plt.subplots(1, len(suites), figsize=(3.4 * len(suites), 2.9), sharey=True, squeeze=False)
    for ax, suite in zip(axes[0], suites):
        ds = d[d.suite == suite]
        for k, (tag, commit, color, label) in enumerate(series):
            for i, (b, r) in enumerate(combos):
                x = ds[(ds.tag == tag) & (ds.commit == commit) & (ds.bid == b) & (ds.rule == r)].routing_accuracy
                if not len(x):
                    continue
                m, lo, hi = ci(x)
                y = i + (k - 1) * 0.24
                ax.plot([lo, hi], [y, y], color=color, lw=1.2)
                ax.plot(m, y, "o", color=color, ms=4.5, mec="white", mew=0.8, label=label if i == 0 else None)
                numbers[f"e1_{suite}_{tag}_{commit}_{b}_{r}_acc"] = m
                numbers[f"e1_{suite}_{tag}_{commit}_{b}_{r}_eff"] = ci(
                    ds[(ds.tag == tag) & (ds.commit == commit) & (ds.bid == b) & (ds.rule == r)].routing_efficiency)[0]
        chance = ds[(ds.bid == "random") & (ds.tag == "raw")].routing_accuracy.mean()
        ax.axvline(chance, color=INK2, lw=1, ls=":")
        ax.text(chance, -0.75, " random bids", color=INK2, fontsize=6.5, va="center")
        ax.set_yticks(range(len(combos)))
        ax.set_yticklabels([f"{b} / {RULE_LABEL[r]}" for b, r in combos])
        ax.set_ylim(len(combos) - 0.5, -1.1)
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("routing accuracy")
        ax.set_title(SUITE_LABEL[suite], loc="left", fontweight="bold")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=6.5)
    save(fig, "e1_zero_shot")
    # Return-level summary for the text
    for suite in suites:
        ds = d[d.suite == suite]
        numbers[f"e1_{suite}_oracle"] = ci(ds.drop_duplicates("seed").oracle)[0]
        numbers[f"e1_{suite}_random_routing"] = ci(ds.drop_duplicates("seed").random_routing)[0]
        for (tag, commit, b, r), g in ds.groupby(["tag", "commit", "bid", "rule"]):
            numbers[f"e1_{suite}_{tag}_{commit}_{b}_{r}_score"] = ci(g.score)[0]


def fig_capacity(df, numbers):
    d = df[df.exp == "e6"]
    if not len(d):
        return
    order = d.groupby("slug").score.mean().sort_values(ascending=False).index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 0.24 * len(order) + 0.9), sharey=True)
    for i, s in enumerate(order):
        g = d[d.slug == s]
        credit = g.credit.iloc[0] if g.n_agents.iloc[0] > 1 else None
        color = CREDIT_COLOR.get(credit, INK2) if credit else INK2
        for ax, col in zip(axes, ("score", "complementarity")):
            m, lo, hi = ci(g[col])
            ax.plot([lo, hi], [i, i], color=color, lw=1.2)
            ax.plot(m, i, "o", color=color, ms=4.5, mec="white", mew=0.8)
        numbers[f"e6_{s}"] = dict(score=ci(g.score), comp=float(g.complementarity.mean()),
                                  mi=float(g.routing_mi.mean()), eff=float(g.effective_agents.mean()))
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([s.replace("-cep", "").replace("-", " / ") for s in order])
    axes[0].set_ylim(len(order) - 0.5, -0.5)
    axes[0].set_xlabel("normalised return (small network)")
    axes[1].set_xlabel("complementarity (oracle - best single agent)")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], marker="o", color=CREDIT_COLOR[c], lw=1.2, ms=4.5, mec="white", label=CREDIT_LABEL[c])
               for c in ("importance", "winners", "responsibility")]
    handles.append(plt.Line2D([], [], marker="o", color=INK2, lw=1.2, ms=4.5, mec="white", label="single agent"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.55, 1.06))
    fig.tight_layout()
    save(fig, "e6_capacity")


def fig_matrices(runs, ref):
    pick = {}
    for r in runs:
        rid = r["id"]
        if rid.startswith("e2/minigrid/value-wta-winners-cep/s0") or rid.startswith("e2/minigrid/value-wta-all-cep/s0") \
                or rid.startswith("e1/minigrid/value-wta-winners-cep/s0"):
            pick[rid.split("/")[0] + ":" + rid.split("/")[2]] = r
    if len(pick) < 2:
        return
    keys = [k for k in ("e1:value-wta-winners-cep", "e2:value-wta-winners-cep", "e2:value-wta-all-cep") if k in pick]
    titles = {"e1:value-wta-winners-cep": "separate training", "e2:value-wta-winners-cep": "joint, winners credit",
              "e2:value-wta-all-cep": "joint, shared credit"}
    fig, axes = plt.subplots(2, len(keys), figsize=(2.3 * len(keys), 3.9), squeeze=False)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seqblue", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    for c, k in enumerate(keys):
        r = pick[k]
        names = [n.replace("SimpleCrossingS9N1", "Crossing").replace("-5x5", "") for n in r["task_names"]]
        perf = normalise(np.array(r["eval"]["perf"]).T, "minigrid", ref).T
        alloc = np.array(main_mech(r)["alloc"])
        alloc = alloc / alloc.sum(1, keepdims=True)
        for rr, (mat, label, vmax) in enumerate([(perf, "return when forced to control", 1.1),
                                                 (alloc, "share of control in auction", 1.0)]):
            ax = axes[rr, c]
            ax.imshow(np.clip(mat, 0, None), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
            for (i, j), v in np.ndenumerate(mat):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if v > 0.6 * vmax else INK)
            ax.set_xticks(range(mat.shape[1]))
            ax.set_xticklabels([f"a{i}" for i in range(mat.shape[1])])
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names if c == 0 else [])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if rr == 0:
                ax.set_title(titles[k], fontsize=7.5)
            if c == 0:
                ax.set_ylabel(label, fontsize=7)
    fig.tight_layout()
    save(fig, "matrices")


def fig_curves(runs, ref):
    want = {"single": ("single PPO", INK), "value-wta-winners-cep": ("value / WTA / winners / episode", C[1]),
            "value-wta-all-cep": ("value / WTA / all / episode", C[0]),
            "gate-proportional-winners-cep": ("gate / prop. / winners / episode", C[4])}
    step1 = "value-wta-winners-c1"
    curves = defaultdict(list)
    for r in runs:
        exp, suite, slug = r["id"].split("/")[:3]
        if suite != "minigrid":
            continue
        if (exp == "e2" and slug in want) or (exp == "e3" and slug == step1):
            xs = np.array([h["step"] for h in r["history"]])
            ys = np.array([np.nanmean(normalise(np.array(h["task_return"]), suite, ref)) for h in r["history"]])
            curves[slug].append((xs, ys))
    if not curves:
        return
    want[step1] = ("value / WTA / winners / every step", C[6])
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for slug, (label, color) in want.items():
        if slug not in curves:
            continue
        n = min(len(x) for x, _ in curves[slug])
        xs = curves[slug][0][0][:n]
        ys = np.array([y[:n] for _, y in curves[slug]])
        m = np.nanmean(ys, 0)
        k = 5
        sm = np.convolve(np.pad(m, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
        ax.plot(xs / 1e6, sm, color=color, lw=1.6, label=label)
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("normalised training return")
    ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "curves")


# ---------------------------------------------------------------------------
# Tables and numbers
# ---------------------------------------------------------------------------


def f2(x):
    return "--" if not np.isfinite(x) else f"{x:.2f}"


def e2_tables(df, numbers):
    d2 = df[df.exp == "e2"]
    os.makedirs(TAB, exist_ok=True)
    lines = []
    for suite in ("minigrid", "minatar"):
        ds = d2[d2.suite == suite]
        if not len(ds):
            continue
        if lines:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{8}}{{l}}{{\textbf{{{SUITE_LABEL[suite]}}} (seeds per cell: {ds.seed.nunique()})}}\\")
        for label, sel in [("single PPO", (ds.n_agents == 1) & ~ds.wide), ("single PPO, matched size", (ds.n_agents == 1) & ds.wide)]:
            g = ds[sel]
            if len(g):
                lines.append(f"{label} & -- & {fmt(*ci(g.score))} & -- & -- & -- & -- & {f2(g.final_entropy.mean())}\\\\")
        for bid, rule in mech_rows(ds):
            for credit in CREDITS:
                g = ds[(ds.bid == bid) & (ds.rule == rule) & (ds.credit == credit) & (ds.n_agents > 1)]
                if not len(g):
                    continue
                lines.append(f"{bid} / {RULE_LABEL[rule]} & {credit} & {fmt(*ci(g.score))} & {g.routing_mi.mean():.2f} & "
                             f"{g.policy_divergence.mean():.2f} & {g.complementarity.mean():.2f} & "
                             f"{g.effective_agents.mean():.2f} & {f2(g.final_entropy.mean())}\\\\")
                numbers[f"e2_{suite}_{bid}_{rule}_{credit}"] = dict(
                    score=ci(g.score), routing_mi=float(g.routing_mi.mean()), div=float(g.policy_divergence.mean()),
                    comp=float(g.complementarity.mean()), eff=float(g.effective_agents.mean()),
                    entropy=float(g.final_entropy.mean()))
        for label, sel in [("single", (ds.n_agents == 1) & ~ds.wide), ("single_wide", (ds.n_agents == 1) & ds.wide)]:
            if sel.any():
                numbers[f"e2_{suite}_{label}"] = ci(ds[sel].score)
    head = [r"\begin{tabular}{llcccccc}", r"\toprule",
            r"Bid / rule & Credit & Score & MI & Div. & Comp. & Eff. & $\mathcal{H}$ \\", r"\midrule"]
    # The whole tabular lives in the generated file: \input inside a tabular breaks \bottomrule.
    with open(os.path.join(TAB, "e2_full.tex"), "w") as f:
        f.write("\n".join(head + lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")


def contrasts(df, numbers):
    """Paired contrasts across matched (suite, bid, rule, seed) cells."""
    d2 = df[(df.exp == "e2") & (df.n_agents > 1)]
    out = []
    for suite in ("minigrid", "minatar"):
        ds = d2[d2.suite == suite]
        for a, b in [("winners", "all"), ("responsibility", "all"), ("responsibility", "winners"),
                     ("importance", "all"), ("winners", "importance"), ("responsibility", "importance")]:
            for col in ("score", "routing_mi", "policy_divergence", "complementarity", "effective_agents"):
                pa = ds[ds.credit == a].set_index(["bid", "rule", "seed"])[col]
                pb = ds[ds.credit == b].set_index(["bid", "rule", "seed"])[col]
                idx = pa.index.intersection(pb.index)
                if not len(idx):
                    continue
                diff = (pa[idx] - pb[idx]).groupby(level="seed").mean()  # average over mechanisms, per seed
                m, lo, hi = ci(diff.values)
                pi = prob_improvement(pa[idx].values, pb[idx].values)
                out.append(dict(suite=suite, contrast=f"{a} - {b}", metric=col, mean=m, lo=lo, hi=hi,
                                p_improve=pi, n_cells=len(idx)))
                numbers[f"contrast_{suite}_{a}_vs_{b}_{col}"] = dict(mean=m, lo=lo, hi=hi, p_improve=pi, n=len(idx))
        # rules and bids (pooled over credit)
        for col in ("score", "routing_mi", "policy_divergence", "complementarity", "final_entropy", "effective_agents"):
            for factor, levels in (("rule", RULES), ("bid", BIDS), ("credit", CREDITS)):
                for lvl in levels:
                    g = ds[ds[factor] == lvl]
                    if len(g):
                        numbers[f"factor_{suite}_{factor}_{lvl}_{col}"] = ci(g.groupby("seed")[col].mean())
    pd.DataFrame(out).to_csv(os.path.join(SUM, "contrasts.csv"), index=False)
    # correlation between specialisation and return
    for suite in ("minigrid", "minatar"):
        ds = d2[d2.suite == suite].groupby(["bid", "rule", "credit"])[["score", "policy_divergence", "routing_mi",
                                                                         "complementarity"]].mean()
        if len(ds) > 3:
            numbers[f"corr_{suite}"] = {c: float(ds.score.corr(ds[c], method="spearman"))
                                        for c in ("policy_divergence", "routing_mi", "complementarity")}


def bid_diagnostic(numbers):
    """Summaries of experiments/bid_ood.py: do E1 specialists bid highest on their own task?"""
    path = os.path.join(SUM, "bid_ood.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        d = json.load(f)
    for suite in ("minigrid", "minatar"):
        rs = [r for r in d.values() if r["suite"] == suite]
        if not rs:
            continue
        off = ~np.eye(len(rs[0]["conf"]), dtype=bool)
        gap = [np.diag(np.array(r["conf"])).mean() - np.array(r["conf"])[off].mean() for r in rs]
        numbers[f"bidood_{suite}_conf_gap"] = float(np.mean(gap))
        numbers[f"bidood_{suite}_conf_top_pct"] = int(round(100 * np.mean([np.mean(r["conf_top_owner"]) for r in rs])))
        numbers[f"bidood_{suite}_val_top_pct"] = int(round(100 * np.mean([np.mean(r["val_top_owner"]) for r in rs])))


def write_tex_numbers(numbers: dict) -> None:
    """Emit every number as a LaTeX macro: \\val{key} (2 decimals), \\val{key.ci} = "m [lo, hi]"."""
    out = []

    def emit(key, v):
        v = str(v).replace("-", "\\ensuremath{-}")  # proper minus signs in text
        out.append("\\expandafter\\def\\csname val@%s\\endcsname{%s}" % (key, v))

    def walk(prefix, v):
        if isinstance(v, dict):
            for k, x in v.items():
                walk(f"{prefix}.{k}" if prefix else str(k), x)
        elif isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) or x is None for x in v):
            m, lo, hi = v
            if m is None:
                return
            emit(prefix, f"{m:.2f}")
            emit(prefix + ".ci", f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
            emit(prefix + ".lo", f"{lo:.2f}")
            emit(prefix + ".hi", f"{hi:.2f}")
        elif isinstance(v, (int, float)) and v is not None and not isinstance(v, bool):
            emit(prefix, f"{v:.2f}" if isinstance(v, float) else str(v))

    walk("", numbers)
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, "numbers.tex"), "w") as f:
        f.write("% generated by experiments/analyze.py; do not edit\n" + "\n".join(out) + "\n")


def main():
    os.makedirs(SUM, exist_ok=True)
    runs = load_runs()
    with open(os.path.join(ROOT, "results", "random_policy.json")) as f:
        random_policy = json.load(f)
    ref = references(runs, random_policy)
    df = table(runs, ref)
    df.to_csv(os.path.join(SUM, "runs.csv"), index=False)
    numbers = {"n_runs": len(runs), "reference_single_ppo": {k: v[1].tolist() for k, v in ref.items()},
               "random_policy": random_policy,
               "train_hours_total": float(df.train_minutes.sum() / 60) if len(df) else 0}
    print(f"{len(runs)} runs loaded; per experiment:", df.groupby(["exp", "suite"]).size().to_dict())
    fig_e2(df, numbers)
    fig_specialisation(df)
    fig_commit(df, numbers)
    fig_overlap(df, numbers)
    fig_continual(runs, ref, numbers)
    fig_zero_shot(runs, ref, numbers)
    fig_capacity(df, numbers)
    fig_matrices(runs, ref)
    fig_curves(runs, ref)
    e2_tables(df, numbers)
    contrasts(df, numbers)
    bid_diagnostic(numbers)

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else round(float(o), 4)
        if isinstance(o, np.integer):
            return int(o)
        return o

    with open(os.path.join(SUM, "numbers.json"), "w") as f:
        json.dump(clean(numbers), f, indent=1)
    write_tex_numbers(clean(numbers))
    print("wrote", SUM, FIG, TAB)


if __name__ == "__main__":
    main()
