"""Chapters 3-4 -- Finite MDPs and dynamic programming.

DP needs the full model p(s', r | s, a). The toy env provides the true one;
on recorded data the model is estimated by counting (rl/model/empirical.py).
Episodes always end (time only moves forward), so with gamma = 1 every method
here converges.

    policy_evaluation   iterative policy evaluation, in place (4.1)
    policy_iteration    evaluation + greedy improvement until stable (4.3)
    value_iteration     Bellman optimality backups (4.4)

The model format is P[s][a] = [(prob, s', reward, done), ...]. A `done`
transition is worth its reward only: the value after the end is zero. An
(s, a) with no transitions (unseen in data) is treated as unavailable.

Background: https://justtej100.github.io/polymarket-and-5-min-btc/#ch4
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..cli import base_parser, make_envs, report, rng_from
from ..core import tabular_greedy_policy
from ..model.empirical import EmpiricalModel

Model = list[list[list[tuple[float, int, float, bool]]]]


def q_value(model: Model, v: np.ndarray, s: int, a: int, gamma: float = 1.0) -> float:
    transitions = model[s][a]
    if not transitions:
        return -np.inf
    return sum(p * (r + (0.0 if done else gamma * v[s2])) for p, s2, r, done in transitions)


def q_from_v(model: Model, v: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    n_states, n_actions = len(model), len(model[0])
    q = np.empty((n_states, n_actions))
    for s in range(n_states):
        for a in range(n_actions):
            q[s, a] = q_value(model, v, s, a, gamma)
    return q


def _state_value(q_row: np.ndarray) -> float:
    finite = q_row[np.isfinite(q_row)]
    return float(finite.max()) if finite.size else 0.0


def policy_evaluation(
    model: Model,
    policy: np.ndarray,
    gamma: float = 1.0,
    theta: float = 1e-8,
    max_sweeps: int = 10_000,
) -> np.ndarray:
    """v_pi for a stochastic policy pi[s, a] (in-place sweeps)."""
    n_states = len(model)
    v = np.zeros(n_states)
    for _ in range(max_sweeps):
        delta = 0.0
        for s in range(n_states):
            total = 0.0
            for a, prob in enumerate(policy[s]):
                if prob == 0:
                    continue
                q = q_value(model, v, s, a, gamma)
                total += prob * (q if np.isfinite(q) else 0.0)
            delta = max(delta, abs(total - v[s]))
            v[s] = total
        if delta < theta:
            break
    return v


def greedy_policy_table(q: np.ndarray) -> np.ndarray:
    """Deterministic pi[s, a] from q (lowest index wins ties, for stability)."""
    policy = np.zeros_like(q)
    for s, row in enumerate(q):
        finite = np.isfinite(row)
        policy[s, int(np.argmax(np.where(finite, row, -np.inf))) if finite.any() else 0] = 1.0
    return policy


def policy_iteration(
    model: Model, gamma: float = 1.0, theta: float = 1e-8, max_iterations: int = 1_000
) -> tuple[np.ndarray, np.ndarray, int]:
    """Returns (v, pi, iterations) for an optimal deterministic policy."""
    n_states, n_actions = len(model), len(model[0])
    policy = np.zeros((n_states, n_actions))
    policy[:, 0] = 1.0  # start from "always hold"
    for iteration in range(1, max_iterations + 1):
        v = policy_evaluation(model, policy, gamma, theta)
        q = q_from_v(model, v, gamma)
        new_policy = greedy_policy_table(q)
        # Stable when the current action is already greedy everywhere.
        current = np.argmax(policy, axis=1)
        best = np.array([_state_value(q[s]) for s in range(n_states)])
        chosen = q[np.arange(n_states), current]
        if np.all(np.where(np.isfinite(chosen), chosen, -np.inf) >= best - 1e-9):
            return v, policy, iteration
        policy = new_policy
    return v, policy, max_iterations


def value_iteration(
    model: Model, gamma: float = 1.0, theta: float = 1e-8, max_sweeps: int = 10_000
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (v*, q*)."""
    n_states = len(model)
    v = np.zeros(n_states)
    for _ in range(max_sweeps):
        delta = 0.0
        for s in range(n_states):
            best = _state_value(np.array([q_value(model, v, s, a, gamma) for a in range(len(model[s]))]))
            delta = max(delta, abs(best - v[s]))
            v[s] = best
        if delta < theta:
            break
    return v, q_from_v(model, v, gamma)


def main(argv: Optional[list[str]] = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--method", choices=("value_iteration", "policy_iteration"), default="value_iteration")
    args = parser.parse_args(argv)
    envs = make_envs(args)
    rng = rng_from(args)

    if envs.kind == "toy":
        model = envs.train.transition_model()
        visited = None
    else:
        # --episodes = random-behaviour episodes used to estimate the model.
        empirical = EmpiricalModel(envs.train.n_states, envs.train.n_actions)
        empirical.collect(envs.train, args.episodes, rng)
        model = empirical.as_table()
        visited = len(empirical.observed_pairs())

    if args.method == "value_iteration":
        _, q = value_iteration(model)
    else:
        v, _, _ = policy_iteration(model)
        q = q_from_v(model, v)
    report(args, envs, "ch04", args.method, tabular_greedy_policy(q, rng), [], {"visited_pairs": visited})


if __name__ == "__main__":
    main()
