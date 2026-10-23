"""Empirical tabular model: count transitions, estimate p(s', r | s, a).

Used by dynamic programming (ch. 4), which needs a full model, and by Dyna /
prioritized sweeping / MCTS (ch. 8), which learn and sample one. Rewards for
a given (s, a, s', done) are averaged, which is enough for expected-value
backups.

Because the recorded market doesn't react to the agent, the model can be
filled from any behaviour -- collect() uses a uniform-random policy so every
legal action gets tried.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

import numpy as np

from ..core import random_policy
from ..env.core import Env

Transition = tuple[float, int, float, bool]  # (prob, s', mean reward, done)


class EmpiricalModel:
    def __init__(self, n_states: int, n_actions: int) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        # (s, a) -> (s', done) -> [count, reward_sum]
        self._counts: dict[tuple[int, int], dict[tuple[int, bool], list[float]]] = defaultdict(dict)
        self._visits = np.zeros((n_states, n_actions), dtype=np.int64)
        self._predecessors: dict[int, set[tuple[int, int]]] = defaultdict(set)

    # -- learning --------------------------------------------------------------

    def update(self, s: int, a: int, r: float, s2: int, done: bool) -> None:
        entry = self._counts[(s, a)].setdefault((s2, done), [0.0, 0.0])
        entry[0] += 1
        entry[1] += r
        self._visits[s, a] += 1
        self._predecessors[s2].add((s, a))

    def collect(self, env: Env, episodes: int, rng: np.random.Generator) -> None:
        policy = random_policy(rng)
        for _ in range(episodes):
            obs = env.reset()
            done = False
            while not done:
                a = policy(obs)
                obs2, r, done, _ = env.step(a)
                self.update(obs.state, a, r, obs2.state, done)
                obs = obs2

    # -- queries ---------------------------------------------------------------

    def visits(self, s: int, a: int) -> int:
        return int(self._visits[s, a])

    def known(self, s: int, a: int) -> bool:
        return self._visits[s, a] > 0

    def observed_pairs(self) -> list[tuple[int, int]]:
        return [tuple(map(int, p)) for p in np.argwhere(self._visits > 0)]

    def transitions(self, s: int, a: int) -> list[Transition]:
        outcomes = self._counts.get((s, a))
        if not outcomes:
            return []
        total = sum(c for c, _ in outcomes.values())
        return [(c / total, s2, r_sum / c, done) for (s2, done), (c, r_sum) in outcomes.items()]

    def sample(self, s: int, a: int, rng: np.random.Generator) -> Optional[tuple[float, int, bool]]:
        """Draws (r, s', done) in proportion to the counts; None if (s, a) is unseen."""
        trans = self.transitions(s, a)
        if not trans:
            return None
        i = rng.choice(len(trans), p=[p for p, *_ in trans])
        _, s2, r, done = trans[i]
        return r, s2, done

    def predecessors(self, s2: int) -> list[tuple[int, int, float]]:
        """(s, a, mean reward) for every observed transition into s2."""
        out = []
        for s, a in self._predecessors.get(s2, ()):
            for (target, _done), (c, r_sum) in self._counts[(s, a)].items():
                if target == s2:
                    out.append((s, a, r_sum / c))
        return out

    def as_table(self) -> list[list[list[Transition]]]:
        """P[s][a] in the same shape as ToyMarketEnv.transition_model().

        Unseen (s, a) pairs get an empty list; DP treats them as worthless.
        """
        return [[self.transitions(s, a) for a in range(self.n_actions)] for s in range(self.n_states)]


class TableModel:
    """A known model (e.g. ToyMarketEnv.transition_model()) with the same
    query interface as EmpiricalModel, so planning code can use either."""

    def __init__(self, table: list[list[list[Transition]]]) -> None:
        self.table = table
        self.n_states = len(table)
        self.n_actions = len(table[0])

    def known(self, s: int, a: int) -> bool:
        return bool(self.table[s][a])

    def transitions(self, s: int, a: int) -> list[Transition]:
        return self.table[s][a]

    def sample(self, s: int, a: int, rng: np.random.Generator) -> Optional[tuple[float, int, bool]]:
        trans = self.table[s][a]
        if not trans:
            return None
        i = rng.choice(len(trans), p=[p for p, *_ in trans])
        _, s2, r, done = trans[i]
        return r, s2, done
