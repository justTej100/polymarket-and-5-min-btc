"""Chapters 9-10 -- On-policy prediction and control with approximation.

Tabular states can't tell second 31 from second 59 of a window; with 300
one-second steps and continuous prices, generalisation is the point. All
methods here are linear in tile-coded features (rl/approx.py).

    gradient_mc_prediction            gradient Monte Carlo for v_pi (9.3)
    semi_gradient_td0                 semi-gradient TD(0) for v_pi (9.3)
    episodic_semi_gradient_sarsa      control (10.1)
    n_step_semi_gradient_sarsa        n-step control (10.2)
    differential_semi_gradient_sarsa  average-reward control on the
                                      continuing stream of windows (10.3);
                                      an aside, since the main task is episodic

Step sizes are given per feature vector: alpha is divided by the number of
active tiles, as the book does.

Background: https://justtej100.github.io/polymarket-and-5-min-btc/#ch9
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..approx import TileCoder, action_tiles, all_action_tiles, linear_q, state_tiles, tile_coder_for
from ..cli import base_parser, make_envs, report, rng_from
from ..core import Policy, epsilon_greedy, greedy, run_episode
from ..env.core import Env, Observation


def gradient_mc_prediction(
    env: Env, policy: Policy, episodes: int, alpha: float = 0.05, coder: Optional[TileCoder] = None
) -> tuple[np.ndarray, TileCoder]:
    coder = coder or tile_coder_for(env)
    w = np.zeros(coder.size)
    step = alpha / coder.n_tilings
    for _ in range(episodes):
        episode = run_episode(env, policy)
        g = 0.0
        for st in reversed(episode.steps):
            g += st.reward
            idx = state_tiles(coder, st.obs)
            w[idx] += step * (g - w[idx].sum())
    return w, coder


def semi_gradient_td0(
    env: Env, policy: Policy, episodes: int, alpha: float = 0.05, coder: Optional[TileCoder] = None
) -> tuple[np.ndarray, TileCoder]:
    coder = coder or tile_coder_for(env)
    w = np.zeros(coder.size)
    step = alpha / coder.n_tilings
    for _ in range(episodes):
        obs, done = env.reset(), False
        while not done:
            obs2, r, done, _ = env.step(policy(obs))
            idx = state_tiles(coder, obs)
            target = r + (0.0 if done else w[state_tiles(coder, obs2)].sum())
            w[idx] += step * (target - w[idx].sum())
            obs = obs2
    return w, coder


def q_policy(w: np.ndarray, coder: TileCoder, n_actions: int, rng: np.random.Generator) -> Policy:
    def act(obs: Observation) -> int:
        return greedy(linear_q(w, all_action_tiles(coder, obs, n_actions)), rng, obs.legal)

    return act


def episodic_semi_gradient_sarsa(
    env: Env,
    episodes: int,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    rng: Optional[np.random.Generator] = None,
    coder: Optional[TileCoder] = None,
) -> tuple[np.ndarray, TileCoder, list[float]]:
    rng = rng or np.random.default_rng()
    coder = coder or tile_coder_for(env)
    w = np.zeros(coder.size)
    step = alpha / coder.n_tilings
    returns = []

    def choose(obs: Observation) -> int:
        return epsilon_greedy(linear_q(w, all_action_tiles(coder, obs, env.n_actions)), epsilon, rng, obs.legal)

    for _ in range(episodes):
        obs, done, total = env.reset(), False, 0.0
        a = choose(obs)
        while not done:
            obs2, r, done, _ = env.step(a)
            total += r
            idx = action_tiles(coder, obs, a)
            if done:
                w[idx] += step * (r - w[idx].sum())
                break
            a2 = choose(obs2)
            target = r + w[action_tiles(coder, obs2, a2)].sum()
            w[idx] += step * (target - w[idx].sum())
            obs, a = obs2, a2
        returns.append(total)
    return w, coder, returns


def n_step_semi_gradient_sarsa(
    env: Env,
    episodes: int,
    n: int = 4,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    rng: Optional[np.random.Generator] = None,
    coder: Optional[TileCoder] = None,
) -> tuple[np.ndarray, TileCoder, list[float]]:
    rng = rng or np.random.default_rng()
    coder = coder or tile_coder_for(env)
    w = np.zeros(coder.size)
    step = alpha / coder.n_tilings
    returns = []

    def choose(obs: Observation) -> int:
        return epsilon_greedy(linear_q(w, all_action_tiles(coder, obs, env.n_actions)), epsilon, rng, obs.legal)

    for _ in range(episodes):
        obs = env.reset()
        observations, actions, rewards = [obs], [choose(obs)], [0.0]
        horizon, t = float("inf"), 0
        while True:
            if t < horizon:
                obs, r, done, _ = env.step(actions[t])
                observations.append(obs)
                rewards.append(r)
                if done:
                    horizon = t + 1
                else:
                    actions.append(choose(obs))
            tau = t - n + 1
            if tau >= 0:
                end = int(min(tau + n, horizon))
                g = sum(rewards[tau + 1 : end + 1])
                if tau + n < horizon:
                    g += w[action_tiles(coder, observations[tau + n], actions[tau + n])].sum()
                idx = action_tiles(coder, observations[tau], actions[tau])
                w[idx] += step * (g - w[idx].sum())
            if tau == horizon - 1:
                break
            t += 1
        returns.append(sum(rewards))
    return w, coder, returns


def differential_semi_gradient_sarsa(
    env: Env,
    steps: int,
    alpha: float = 0.1,
    beta: float = 0.01,
    epsilon: float = 0.1,
    rng: Optional[np.random.Generator] = None,
    coder: Optional[TileCoder] = None,
) -> tuple[np.ndarray, TileCoder, float, list[float]]:
    """Treats back-to-back windows as one continuing task: when a window ends
    the next begins. Returns (w, coder, average reward estimate, per-window P&L)."""
    rng = rng or np.random.default_rng()
    coder = coder or tile_coder_for(env)
    w = np.zeros(coder.size)
    step = alpha / coder.n_tilings
    avg_reward = 0.0
    window_returns: list[float] = []
    running = 0.0

    def choose(obs: Observation) -> int:
        return epsilon_greedy(linear_q(w, all_action_tiles(coder, obs, env.n_actions)), epsilon, rng, obs.legal)

    obs = env.reset()
    a = choose(obs)
    for _ in range(steps):
        obs2, r, done, _ = env.step(a)
        running += r
        if done:
            window_returns.append(running)
            running = 0.0
            obs2 = env.reset()  # the stream continues into the next window
        a2 = choose(obs2)
        idx = action_tiles(coder, obs, a)
        delta = r - avg_reward + w[action_tiles(coder, obs2, a2)].sum() - w[idx].sum()
        avg_reward += beta * delta
        w[idx] += step * delta
        obs, a = obs2, a2
    return w, coder, avg_reward, window_returns


METHODS = ("sarsa", "n_step_sarsa", "differential_sarsa")


def main(argv: Optional[list[str]] = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--method", choices=METHODS, default="sarsa")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--epsilon", type=float, default=0.1)
    args = parser.parse_args(argv)
    envs = make_envs(args)
    rng = rng_from(args)
    env = envs.train
    extra: dict = {}
    if args.method == "differential_sarsa":
        decisions = getattr(env, "decisions_per_episode", None) or getattr(env, "horizon")
        w, coder, avg, returns = differential_semi_gradient_sarsa(
            env, args.episodes * decisions, args.alpha, epsilon=args.epsilon, rng=rng
        )
        extra["average_reward"] = avg
    elif args.method == "n_step_sarsa":
        w, coder, returns = n_step_semi_gradient_sarsa(env, args.episodes, args.n, args.alpha, args.epsilon, rng)
    else:
        w, coder, returns = episodic_semi_gradient_sarsa(env, args.episodes, args.alpha, args.epsilon, rng)
    report(args, envs, "ch09_10", args.method, q_policy(w, coder, env.n_actions, rng), returns, extra)


if __name__ == "__main__":
    main()
