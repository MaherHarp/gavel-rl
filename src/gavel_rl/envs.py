"""Multi-task environments with a common observation and action space.

Every task is wrapped in a small adapter exposing ``reset() -> obs`` and
``step(a) -> (obs, reward, terminated, truncated)`` where ``obs`` is a float32
array of shape ``(C, H, W)``.  A :class:`MultiTaskEnv` samples one task per
episode from an *active* task set (which can be changed during training to
build continual-learning schedules) and reports the task id so that
allocation statistics can be computed.  Task identity is never given to the
agents: they must infer it from observations.

Built-in suites
---------------
``minigrid``  DoorKey-5x5, LavaGapS5, Unlock, SimpleCrossingS9N1: two key-and-door
              tasks and two hazard-navigation tasks.  Egocentric 7x7 views,
              one-hot encoded into 20 channels, 7 actions.
``minatar``   Breakout, Freeway, Space Invaders, Asterix (MinAtar, Young & Tian
              2019): miniature Atari games on a 10x10 grid.  Game channels are
              zero-padded into a *shared* 10-channel space, so (as in pixel
              Atari) the same input unit means different things in different
              games.  6 actions (full action set).
``conflict``  A tiny synthetic diagnostic: K tasks whose rewarded action
              sequences disagree, identified only through a noisy cue.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Single-task adapters
# ---------------------------------------------------------------------------


class TaskAdapter:
    """Minimal interface for one task."""

    name: str = "task"
    obs_shape: tuple[int, int, int]
    n_actions: int

    def reset(self) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool]:  # pragma: no cover
        raise NotImplementedError


class MiniGridTask(TaskAdapter):
    """One-hot encoded egocentric MiniGrid view (object, colour, state)."""

    N_OBJ, N_COL, N_STATE = 11, 6, 3

    def __init__(self, env_id: str, seed: int):
        import gymnasium as gym
        import minigrid  # noqa: F401  (registers the environments)

        self.env = gym.make(env_id)
        self.name = env_id.replace("MiniGrid-", "").replace("-v0", "")
        self._seed = seed
        self._first = True
        self.n_actions = int(self.env.action_space.n)
        self.obs_shape = (self.N_OBJ + self.N_COL + self.N_STATE, 7, 7)
        self._eye_obj = np.eye(self.N_OBJ, dtype=np.float32)
        self._eye_col = np.eye(self.N_COL, dtype=np.float32)
        self._eye_st = np.eye(self.N_STATE, dtype=np.float32)

    def _encode(self, obs) -> np.ndarray:
        img = obs["image"]  # (7, 7, 3) ints
        o = self._eye_obj[np.clip(img[..., 0], 0, self.N_OBJ - 1)]
        c = self._eye_col[np.clip(img[..., 1], 0, self.N_COL - 1)]
        s = self._eye_st[np.clip(img[..., 2], 0, self.N_STATE - 1)]
        return np.concatenate([o, c, s], axis=-1).transpose(2, 0, 1).copy()

    def reset(self) -> np.ndarray:
        if self._first:
            obs, _ = self.env.reset(seed=int(self._seed) % (2**32))
            self._first = False
        else:
            obs, _ = self.env.reset()
        return self._encode(obs)

    def step(self, action: int):
        obs, r, term, trunc, _ = self.env.step(int(action))
        return self._encode(obs), float(r), bool(term), bool(trunc)


class MinAtarTask(TaskAdapter):
    """MinAtar game with channels padded into a shared channel space."""

    def __init__(self, game: str, seed: int, n_channels: int = 10, max_steps: int = 1000,
                 sticky_action_prob: float = 0.1):
        from minatar import Environment

        self.env = Environment(game, sticky_action_prob=sticky_action_prob)
        self.env.seed(int(seed) % (2**32))
        self.name = game
        self.n_actions = int(self.env.num_actions())
        self.obs_shape = (n_channels, 10, 10)
        self.max_steps = max_steps
        self._t = 0

    def _obs(self) -> np.ndarray:
        s = self.env.state().astype(np.float32).transpose(2, 0, 1)
        out = np.zeros(self.obs_shape, dtype=np.float32)
        out[: s.shape[0]] = s
        return out

    def reset(self) -> np.ndarray:
        self.env.reset()
        self._t = 0
        return self._obs()

    def step(self, action: int):
        r, term = self.env.act(int(action))
        self._t += 1
        trunc = (not term) and self._t >= self.max_steps
        return self._obs(), float(r), bool(term), bool(trunc)


class ConflictTask(TaskAdapter):
    """Synthetic diagnostic task with conflicting optimal actions.

    The observation is a ``(K + T + D, 1, 1)`` vector: a one-hot task cue that
    is replaced with a random cue with probability ``cue_noise`` on each step,
    a one-hot phase indicator over the horizon ``T`` and ``D`` Gaussian
    distractor features.  Task ``k`` rewards action
    ``(k + t) mod A`` at step ``t``; any other action ends the episode.  A
    policy must therefore read the cue and the phase, and different tasks
    demand different actions in otherwise identical states.
    """

    def __init__(self, task: int, n_tasks: int, seed: int, n_actions: int = 4,
                 horizon: int = 8, cue_noise: float = 0.1, n_distract: int = 4):
        self.k, self.K, self.A, self.T = task, n_tasks, n_actions, horizon
        self.cue_noise, self.D = cue_noise, n_distract
        self.rng = np.random.default_rng(seed)
        self.name = f"conflict{task}"
        self.n_actions = n_actions
        self.obs_shape = (n_tasks + horizon + n_distract, 1, 1)
        self._t = 0

    def _obs(self) -> np.ndarray:
        o = np.zeros(self.obs_shape[0], dtype=np.float32)
        cue = self.k if self.rng.random() > self.cue_noise else int(self.rng.integers(self.K))
        o[cue] = 1.0
        o[self.K + min(self._t, self.T - 1)] = 1.0
        o[self.K + self.T:] = self.rng.standard_normal(self.D).astype(np.float32)
        return o.reshape(self.obs_shape)

    def reset(self) -> np.ndarray:
        self._t = 0
        return self._obs()

    def step(self, action: int):
        correct = int(action) == (self.k + self._t) % self.A
        self._t += 1
        term = (not correct) or self._t >= self.T
        return self._obs(), float(correct), bool(term), False


# ---------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------

MINIGRID_TASKS = (
    "MiniGrid-DoorKey-5x5-v0",
    "MiniGrid-LavaGapS5-v0",
    "MiniGrid-Unlock-v0",
    "MiniGrid-SimpleCrossingS9N1-v0",
)
MINATAR_TASKS = ("breakout", "freeway", "space_invaders", "asterix")


@dataclass(frozen=True)
class Suite:
    name: str
    task_names: tuple[str, ...]
    make: Callable[[int, int], TaskAdapter]  # (task_index, seed) -> adapter

    @property
    def n_tasks(self) -> int:
        return len(self.task_names)


def make_suite(name: str, **kwargs) -> Suite:
    """Return a named suite.  ``kwargs`` are forwarded to the task adapters."""
    if name == "minigrid":
        tasks = tuple(kwargs.pop("tasks", MINIGRID_TASKS))
        return Suite(name, tuple(t.replace("MiniGrid-", "").replace("-v0", "") for t in tasks),
                     lambda i, s: MiniGridTask(tasks[i], s))
    if name == "minatar":
        tasks = tuple(kwargs.pop("tasks", MINATAR_TASKS))
        max_steps = int(kwargs.pop("max_steps", 1000))
        return Suite(name, tasks, lambda i, s: MinAtarTask(tasks[i], s, max_steps=max_steps))
    if name == "conflict":
        k = int(kwargs.pop("n_tasks", 4))
        cue_noise = float(kwargs.pop("cue_noise", 0.1))
        return Suite(name, tuple(f"conflict{i}" for i in range(k)),
                     lambda i, s: ConflictTask(i, k, s, cue_noise=cue_noise))
    raise ValueError(f"unknown suite {name!r}")


# ---------------------------------------------------------------------------
# Multi-task episode sampler
# ---------------------------------------------------------------------------


class MultiTaskEnv:
    """Samples a task per episode from the active set; keeps one adapter per task."""

    def __init__(self, suite: Suite, seed: int, active: Sequence[int] | None = None):
        self.suite = suite
        self.rng = np.random.default_rng(seed)
        self.tasks = [suite.make(i, seed * 7919 + i) for i in range(suite.n_tasks)]
        shapes = {t.obs_shape for t in self.tasks}
        if len(shapes) != 1:
            raise ValueError(f"tasks in a suite must share an observation shape, got {shapes}")
        self.obs_shape = self.tasks[0].obs_shape
        self.n_actions = max(t.n_actions for t in self.tasks)
        self.active = list(range(suite.n_tasks)) if active is None else list(active)
        self.task = -1

    def set_active(self, active: Sequence[int]) -> None:
        self.active = list(active)

    def reset(self, task: int | None = None) -> np.ndarray:
        self.task = int(self.rng.choice(self.active)) if task is None else int(task)
        return self.tasks[self.task].reset()

    def step(self, action: int):
        t = self.tasks[self.task]
        # Actions beyond a task's range are mapped to a valid action (modulo).
        return t.step(int(action) % t.n_actions)


class VecEnv:
    """Synchronous vector of :class:`MultiTaskEnv` with automatic reset.

    ``step`` returns ``(obs, reward, done, new_episode)`` where ``new_episode``
    marks environments whose *returned* observation starts a new episode, and
    appends finished-episode records ``(task, return, length)`` to
    ``self.finished``.
    """

    def __init__(self, suite: Suite, n_envs: int, seed: int, active: Sequence[int] | None = None,
                 fixed_task: int | None = None):
        self.envs = [MultiTaskEnv(suite, seed * 1000 + i, active) for i in range(n_envs)]
        self.n = n_envs
        self.obs_shape = self.envs[0].obs_shape
        self.n_actions = self.envs[0].n_actions
        self.n_tasks = suite.n_tasks
        self.fixed_task = fixed_task
        self.ep_ret = np.zeros(n_envs)
        self.ep_len = np.zeros(n_envs, dtype=np.int64)
        self.finished: list[tuple[int, float, int]] = []

    @property
    def tasks(self) -> np.ndarray:
        return np.array([e.task for e in self.envs], dtype=np.int64)

    def set_active(self, active: Sequence[int]) -> None:
        for e in self.envs:
            e.set_active(active)

    def reset(self) -> np.ndarray:
        self.ep_ret[:] = 0
        self.ep_len[:] = 0
        return np.stack([e.reset(self.fixed_task) for e in self.envs])

    def step(self, actions: np.ndarray):
        obs = np.empty((self.n, *self.obs_shape), dtype=np.float32)
        rew = np.zeros(self.n, dtype=np.float32)
        done = np.zeros(self.n, dtype=bool)
        for i, (e, a) in enumerate(zip(self.envs, actions)):
            o, r, term, trunc = e.step(int(a))
            self.ep_ret[i] += r
            self.ep_len[i] += 1
            rew[i] = r
            if term or trunc:
                done[i] = True
                self.finished.append((e.task, float(self.ep_ret[i]), int(self.ep_len[i])))
                self.ep_ret[i] = 0
                self.ep_len[i] = 0
                o = e.reset(self.fixed_task)
            obs[i] = o
        return obs, rew, done, done.copy()

    def pop_finished(self) -> list[tuple[int, float, int]]:
        out, self.finished = self.finished, []
        return out
