"""Render an animated GIF of an internal auction deciding who controls the agent.

For each MiniGrid task, one episode is played: at the start of the episode
every agent submits a bid (its value estimate), the highest bidder wins
control for the whole episode, and the winner plays.  The task label is
never shown to the agents; they must recognise it from what they see.

    python examples/render_demo.py results/models/e1__minigrid__value-wta-winners-cep__s0.pt \
        --calibrate 150000 --out docs/assets/demo.gif

``--calibrate`` first runs the short bid-calibration phase from the paper
(only value heads are trained, on episodes handed to random agents), which
is what makes value bids comparable across specialists.  Episodes are
illustrative: for each task the first episode (from a fixed seed) that
finishes within ``--max-len`` steps is shown.
"""

from __future__ import annotations

import argparse
import copy
import os

import numpy as np
import torch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from gavel_rl.envs import MiniGridTask
from gavel_rl.trainer import Mechanism, Trainer, load_model

COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]  # Okabe-Ito, colour-blind safe
BG, INK, MUTED, GRID = "#FFFFFF", "#1A1A1A", "#6B6B6B", "#E4E4E4"
W, H, BOARD = 880, 440, 380


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                             weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


F_TITLE, F_H, F_B, F_S = font(22, True), font(16, True), font(15), font(13)


def fit(frame: np.ndarray, box: int) -> Image.Image:
    img = Image.fromarray(frame)
    k = max(1, min(box // img.width, box // img.height))
    img = img.resize((img.width * k, img.height * k), Image.NEAREST)
    if max(img.size) > box:
        img.thumbnail((box, box), Image.LANCZOS)
    return img


def compose(frame, task_name, bids, winner, owners, step, ret, phase, mech_label) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    # game board, framed in the controller's colour
    board = fit(frame, BOARD)
    bx, by = 30 + (BOARD - board.width) // 2, 30 + (BOARD - board.height) // 2
    col = COLORS[winner] if winner is not None else GRID
    d.rounded_rectangle([bx - 7, by - 7, bx + board.width + 6, by + board.height + 6], 8, outline=col, width=6)
    im.paste(board, (bx, by))

    x0 = 30 + BOARD + 40
    d.text((x0, 26), "Who should be in control?", font=F_TITLE, fill=INK)
    d.text((x0, 58), f"Task: {task_name}", font=F_H, fill=INK)
    d.text((x0 + d.textlength(f"Task: {task_name}", font=F_H) + 8, 60), "(hidden from the agents)",
           font=F_S, fill=MUTED)
    d.text((x0, 86), mech_label, font=F_S, fill=MUTED)

    # bids, drawn from a zero line (bids are centred across agents)
    top, row, bar_w = 146, 46, 200
    zx = x0 + 150 + bar_w // 2
    scale = (bar_w // 2 - 6) / max(1e-6, float(np.abs(bids).max())) if bids is not None else 0
    d.text((x0, top - 22), "bids at the auction", font=F_S, fill=MUTED)
    d.line([zx, top - 4, zx, top + row * len(owners) - 10], fill=GRID, width=2)
    for i, own in enumerate(owners):
        y = top + i * row
        won = winner == i
        d.ellipse([x0, y + 4, x0 + 14, y + 18], fill=COLORS[i])
        d.text((x0 + 22, y + 1), f"Agent {i + 1}", font=F_H if won else F_B, fill=INK)
        d.text((x0 + 22, y + 21), f"trained on {own}", font=F_S, fill=MUTED)
        if bids is not None:
            v = float(bids[i]) * scale
            x1, x2 = (zx, zx + v) if v >= 0 else (zx + v, zx)
            d.rounded_rectangle([x1, y + 6, max(x2, x1 + 2), y + 22], 4, fill=COLORS[i] if won else "#C9C9C9")
            d.text((zx + bar_w // 2 + 10, y + 5), f"{bids[i]:+.2f}", font=F_S, fill=INK if won else MUTED)

    y = top + row * len(owners) + 14
    if winner is not None:
        d.text((x0, y), "In control:", font=F_B, fill=INK)
        d.text((x0 + d.textlength("In control: ", font=F_B), y), f"Agent {winner + 1}", font=F_H, fill=COLORS[winner])
    status = {"auction": "auction in progress…", "play": f"step {step}",
              "done": f"step {step}  ·  solved, return {ret:.2f}" if ret > 0 else f"step {step}  ·  failed"}[phase]
    d.text((x0, y + 26), status, font=F_B, fill=INK if phase != "done" else ("#1B7F3B" if ret > 0 else "#B3261E"))
    d.text((W - 16, H - 14), "gavel-rl", font=F_S, fill=MUTED, anchor="rs")
    return im


def play(model, mech, task: MiniGridTask, seed: int, max_len: int):
    """One episode under the auction; returns frames, bids, winner and return."""
    import gymnasium as gym

    task.env = gym.make(task.env.spec.id, render_mode="rgb_array")
    task._seed, task._first = seed, True
    obs = task.reset()
    mech.reset_hold()
    gen = torch.Generator().manual_seed(seed)
    eligible = torch.ones(1, model.n_agents, dtype=torch.bool)
    frames, ret, bids, winner = [task.env.render()], 0.0, None, None
    for t in range(max_len):
        out = mech.act(model, torch.from_numpy(obs)[None], eligible, generator=gen)
        if bids is None:
            bids, winner = out["bids"][0].numpy(), int(out["controller"][0])
        obs, r, term, trunc = task.step(int(out["action"][0]))
        ret += r
        frames.append(task.env.render())
        if term or trunc:
            return frames, bids, winner, ret
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--calibrate", type=float, default=0, help="bid-calibration steps before rendering")
    p.add_argument("--out", default="demo.gif")
    p.add_argument("--max-len", type=int, default=45)
    p.add_argument("--fps", type=float, default=7)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    cfg, model, norm = load_model(a.checkpoint)
    assert cfg.suite == "minigrid", "the renderer draws MiniGrid tasks"
    if a.calibrate > 0:
        ccfg = copy.deepcopy(cfg)
        ccfg.total_steps, ccfg.trainable, ccfg.episode_assignment = int(a.calibrate), "value_heads", "random"
        ccfg.credit, ccfg.overlap, ccfg.seed = "winners", 1.0, cfg.seed + 10_000
        tr = Trainer(ccfg, model=model)
        print(f"calibrating value heads for {int(a.calibrate):,} steps ...", flush=True)
        tr.train()
        norm = tr.mech.normalizer
    model.eval()
    mech = Mechanism("value", "wta", eps=0.0, normalizer=copy.deepcopy(norm), commit=0)
    label = "value bids · winner takes all · held for the episode"

    from gavel_rl.envs import MINIGRID_TASKS
    names = [t.replace("MiniGrid-", "").replace("-v0", "") for t in MINIGRID_TASKS]
    owners = [names[i % len(names)] for i in range(model.n_agents)]  # agent i trained on task i (E1)
    hold = max(1, int(a.fps * 1.2))
    images, durations = [], []
    for j, env_id in enumerate(MINIGRID_TASKS):
        task = MiniGridTask(env_id, a.seed)
        for s in range(a.seed, a.seed + 200):
            ep = play(model, mech, task, 1000 * j + s, a.max_len)
            if ep is not None and ep[3] > 0:
                break
        else:
            raise RuntimeError(f"no finished episode found for {env_id}")
        frames, bids, winner, ret = ep
        print(f"{names[j]}: agent {winner + 1} wins (bids {np.round(bids, 2)}), return {ret:.2f}, {len(frames) - 1} steps")
        images.append(compose(frames[0], names[j], None, None, owners, 0, 0, "auction", label))
        durations.append(900)
        images.append(compose(frames[0], names[j], bids, winner, owners, 0, 0, "play", label))
        durations.append(1100)
        for t, fr in enumerate(frames[1:], 1):
            last = t == len(frames) - 1
            images.append(compose(fr, names[j], bids, winner, owners, t, ret, "done" if last else "play", label))
            durations.append(int(1000 * hold / a.fps) if last else int(1000 / a.fps))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pal = [im.convert("P", palette=Image.ADAPTIVE, colors=256, dither=Image.NONE) for im in images]
    pal[0].save(a.out, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print(f"wrote {a.out} ({len(images)} frames, {os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
