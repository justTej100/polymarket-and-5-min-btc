"""Chapter 6 -- Temporal-difference learning.

Bootstrapped one-step updates, learned during the window instead of after it.

    td0_prediction      TD(0) estimate of v_pi (6.1)
    sarsa               on-policy TD control (6.4)
    q_learning          off-policy TD control (6.5)
    expected_sarsa      expectation over the next action (6.6)
    double_q_learning   two estimates to remove maximisation bias (6.7)

All control methods act epsilon-greedily over legal actions; a terminal
transition bootstraps from zero.

Background: https://justtej100.github.io/polymarket-and-5-min-btc/#ch6
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..cli import base_parser, make_envs, report, rng_from
from ..core import Policy, epsilon_greedy, epsilon_greedy_probs, greedy, masked, tabular_greedy_policy
from ..env.core import Env


def td0_prediction(env: Env, policy: Policy, episodes: int, alpha: float = 0.05) -> np.ndarray:
    v = np.zeros(env.n_states)
    for _ in range(episodes):
        obs, done = env.reset(), False
        while not done:
            obs2, r, done, _ = env.step(policy(obs))
            target = r + (0.0 if done else v[obs2.state])
            v[obs.state] += alpha * (target - v[obs.state])
            obs = obs2
    return v


def sarsa(
    env: Env,
    episodes: int,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, list[float]]:
    rng = rng or np.random.default_rng()
    q = np.zeros((env.n_states, env.n_actions))
    returns = []
    for _ in range(episodes):
        obs, done, total = env.reset(), False, 0.0
        a = epsilon_greedy(q[obs.state], epsilon, rng, obs.legal)
        while not done:
            obs2, r, done, _ = env.step(a)
            total += r
            if done:
                q[obs.state, a] += alpha * (r - q[obs.state, a])
                break
            a2 = epsilon_greedy(q[obs2.state], epsilon, rng, obs2.legal)
            q[obs.state, a] += alpha * (r + q[obs2.state, a2] - q[obs.state, a])
            obs, a = obs2, a2
        returns.append(total)
    return q, returns


def q_learning(
    env: Env,
    episodes: int,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, list[float]]:
    rng = rng or np.random.default_rng()
    q = np.zeros((env.n_states, env.n_actions))
    returns = []
    for _ in range(episodes):
        obs, done, total = env.reset(), False, 0.0
        while not done:
            a = epsilon_greedy(q[obs.state], epsilon, rng, obs.legal)
            obs2, r, done, _ = env.step(a)
            total += r
            best_next = 0.0 if done else masked(q[obs2.state], obs2.legal).max()
            q[obs.state, a] += alpha * (r + best_next - q[obs.state, a])
            obs = obs2
        returns.append(total)
    return q, returns


def expected_sarsa(
    env: Env,
    episodes: int,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, list[float]]:
    rng = rng or np.random.default_rng()
    q = np.zeros((env.n_states, env.n_actions))
    returns = []
    for _ in range(episodes):
        obs, done, total = env.reset(), False, 0.0
        while not done:
            a = epsilon_greedy(q[obs.state], epsilon, rng, obs.legal)
            obs2, r, done, _ = env.step(a)
            total += r
            if done:
                expected = 0.0
            else:
                expected = float(epsilon_greedy_probs(q[obs2.state], epsilon, obs2.legal) @ q[obs2.state])
            q[obs.state, a] += alpha * (r + expected - q[obs.state, a])
            obs = obs2
        returns.append(total)
    return q, returns


def double_q_learning(
    env: Env,
    episodes: int,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, list[float]]:
    """Returns (Q1 + Q2) / 2 and per-episode returns."""
    rng = rng or np.random.default_rng()
    q1 = np.zeros((env.n_states, env.n_actions))
    q2 = np.zeros((env.n_states, env.n_actions))
    returns = []
    for _ in range(episodes):
        obs, done, total = env.reset(), False, 0.0
        while not done:
            a = epsilon_greedy(q1[obs.state] + q2[obs.state], epsilon, rng, obs.legal)
            obs2, r, done, _ = env.step(a)
            total += r
            update, other = (q1, q2) if rng.random() < 0.5 else (q2, q1)
            if done:
                target = r
            else:
                a_star = greedy(update[obs2.state], rng, obs2.legal)
                target = r + other[obs2.state, a_star]
            update[obs.state, a] += alpha * (target - update[obs.state, a])
            obs = obs2
        returns.append(total)
    return (q1 + q2) / 2, returns


METHODS = {
    "sarsa": sarsa,
    "q_learning": q_learning,
    "expected_sarsa": expected_sarsa,
    "double_q_learning": double_q_learning,
}


def main(argv: Optional[list[str]] = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--method", choices=sorted(METHODS), default="q_learning")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--epsilon", type=float, default=0.1)
    args = parser.parse_args(argv)
    envs = make_envs(args)
    rng = rng_from(args)
    q, returns = METHODS[args.method](envs.train, args.episodes, args.alpha, args.epsilon, rng)
    report(args, envs, "ch06", args.method, tabular_greedy_policy(q, rng), returns)


if __name__ == "__main__":
    main()
