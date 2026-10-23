"""Small helpers shared by every chapter: action selection and episode loops."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from .env.core import Env, Observation

Policy = Callable[[Observation], int]


def masked(values: np.ndarray, legal: Optional[Sequence[bool]]) -> np.ndarray:
    if legal is None:
        return values
    out = np.array(values, dtype=float, copy=True)
    out[~np.asarray(legal, dtype=bool)] = -np.inf
    return out


def argmax_random(values: np.ndarray, rng: np.random.Generator) -> int:
    """argmax with random tie-breaking (the book's convention)."""
    best = np.flatnonzero(values == values.max())
    return int(rng.choice(best))


def greedy(q_row: np.ndarray, rng: np.random.Generator, legal: Optional[Sequence[bool]] = None) -> int:
    return argmax_random(masked(q_row, legal), rng)


def epsilon_greedy(
    q_row: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
    legal: Optional[Sequence[bool]] = None,
) -> int:
    if rng.random() < epsilon:
        choices = np.arange(len(q_row)) if legal is None else np.flatnonzero(legal)
        return int(rng.choice(choices))
    return greedy(q_row, rng, legal)


def epsilon_greedy_probs(
    q_row: np.ndarray, epsilon: float, legal: Optional[Sequence[bool]] = None
) -> np.ndarray:
    """pi(.|s) for epsilon-greedy over legal actions (ties share the greedy mass)."""
    n = len(q_row)
    allowed = np.ones(n, dtype=bool) if legal is None else np.asarray(legal, dtype=bool)
    probs = np.zeros(n)
    probs[allowed] = epsilon / allowed.sum()
    values = masked(q_row, allowed)
    best = np.flatnonzero(values == values.max())
    probs[best] += (1.0 - epsilon) / len(best)
    return probs


def softmax(preferences: np.ndarray, legal: Optional[Sequence[bool]] = None) -> np.ndarray:
    prefs = masked(preferences, legal)
    prefs = prefs - prefs[np.isfinite(prefs)].max()
    exp = np.where(np.isfinite(prefs), np.exp(prefs), 0.0)
    return exp / exp.sum()


@dataclass
class Step:
    obs: Observation
    action: int
    reward: float


@dataclass
class Episode:
    steps: list[Step] = field(default_factory=list)
    final_obs: Optional[Observation] = None

    @property
    def total_return(self) -> float:
        return float(sum(s.reward for s in self.steps))


def run_episode(env: Env, policy: Policy, reset_kwargs: Optional[dict] = None) -> Episode:
    obs = env.reset(**(reset_kwargs or {}))
    episode = Episode()
    done = False
    while not done:
        action = policy(obs)
        next_obs, reward, done, _ = env.step(action)
        episode.steps.append(Step(obs, action, reward))
        obs = next_obs
    episode.final_obs = obs
    return episode


def random_policy(rng: np.random.Generator) -> Policy:
    """Uniform over legal actions -- the usual behaviour policy for exploration."""

    def act(obs: Observation) -> int:
        return int(rng.choice(obs.legal_actions()))

    return act


def tabular_greedy_policy(q: np.ndarray, rng: np.random.Generator) -> Policy:
    def act(obs: Observation) -> int:
        return greedy(q[obs.state], rng, obs.legal)

    return act
