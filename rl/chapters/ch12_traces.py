"""Chapter 12 -- Eligibility traces.

Traces spread each TD error back over recently active features, so a good
entry at second 40 can get credit from a payoff at second 300 without storing
the whole window. lambda = 0 is one-step TD; lambda = 1 approaches Monte Carlo.

    semi_gradient_td_lambda   accumulating traces for v_pi (12.2)
    sarsa_lambda              linear Sarsa(lambda) with binary features,
                              accumulating or replacing traces (12.7)
    true_online_sarsa_lambda  dutch traces, equivalent to the online
                              lambda-return (12.8)

Traces are dense arrays over the tile table, decayed every step (gamma = 1).

Background: https://justtej100.github.io/polymarket-and-5-min-btc/#ch12
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..approx import TileCoder, action_tiles, all_action_tiles, linear_q, state_tiles, tile_coder_for
from ..chapters.ch09_10_approx import q_policy
from ..cli import base_parser, make_envs, report, rng_from
from ..core import Policy, epsilon_greedy
from ..env.core import Env, Observation


def semi_gradient_td_lambda(
    env: Env, policy: Policy, episodes: int, lam: float = 0.8, alpha: float = 0.05,
    coder: Optional[TileCoder] = None,
) -> tuple[np.ndarray, TileCoder]:
    coder = coder or tile_coder_for(env)
    w = np.zeros(coder.size)
    step = alpha / coder.n_tilings
    for _ in range(episodes):
        z = np.zeros(coder.size)
        obs, done = env.reset(), False
        while not done:
            obs2, r, done, _ = env.step(policy(obs))
            idx = state_tiles(coder, obs)
            z *= lam
            z[idx] += 1.0
            delta = r + (0.0 if done else w[state_tiles(coder, obs2)].sum()) - w[idx].sum()
            w += step * delta * z
            obs = obs2
    return w, coder


def _chooser(w, coder, n_actions, epsilon, rng):
    def choose(obs: Observation) -> int:
        return epsilon_greedy(linear_q(w, all_action_tiles(coder, obs, n_actions)), epsilon, rng, obs.legal)

    return choose


def sarsa_lambda(
    env: Env, episodes: int, lam: float = 0.8, alpha: float = 0.1, epsilon: float = 0.1,
    replacing: bool = True, rng: Optional[np.random.Generator] = None, coder: Optional[TileCoder] = None,
) -> tuple[np.ndarray, TileCoder, list[float]]:
    rng = rng or np.random.default_rng()
    coder = coder or tile_coder_for(env)
    w = np.zeros(coder.size)
    step = alpha / coder.n_tilings
    choose = _chooser(w, coder, env.n_actions, epsilon, rng)
    returns = []
    for _ in range(episodes):
        z = np.zeros(coder.size)
        obs, done, total = env.reset(), False, 0.0
        a = choose(obs)
        while not done:
            obs2, r, done, _ = env.step(a)
            total += r
            idx = action_tiles(coder, obs, a)
            delta = r - w[idx].sum()
            if replacing:
                z[idx] = 1.0
            else:
                z[idx] += 1.0
            if done:
                w += step * delta * z
                break
            a2 = choose(obs2)
            delta += w[action_tiles(coder, obs2, a2)].sum()
            w += step * delta * z
            z *= lam
            obs, a = obs2, a2
        returns.append(total)
    return w, coder, returns


def true_online_sarsa_lambda(
    env: Env, episodes: int, lam: float = 0.8, alpha: float = 0.1, epsilon: float = 0.1,
    rng: Optional[np.random.Generator] = None, coder: Optional[TileCoder] = None,
) -> tuple[np.ndarray, TileCoder, list[float]]:
    rng = rng or np.random.default_rng()
    coder = coder or tile_coder_for(env)
    w = np.zeros(coder.size)
    step = alpha / coder.n_tilings
    choose = _chooser(w, coder, env.n_actions, epsilon, rng)
    returns = []
    for _ in range(episodes):
        obs, total = env.reset(), 0.0
        a = choose(obs)
        x = action_tiles(coder, obs, a)
        z = np.zeros(coder.size)
        q_old = 0.0
        done = False
        while not done:
            obs2, r, done, _ = env.step(a)
            total += r
            if done:
                x2, a2 = None, None
                q2 = 0.0
            else:
                a2 = choose(obs2)
                x2 = action_tiles(coder, obs2, a2)
                q2 = w[x2].sum()
            q = w[x].sum()
            delta = r + q2 - q
            # Dutch trace: z = gamma lam z + (1 - alpha gamma lam z.x) x
            z_dot_x = z[x].sum()
            z *= lam
            z[x] += 1.0 - step * lam * z_dot_x
            w += step * (delta + q - q_old) * z
            w[x] -= step * (q - q_old)
            q_old = q2
            if not done:
                x, a = x2, a2
        returns.append(total)
    return w, coder, returns


METHODS = {"sarsa_lambda": sarsa_lambda, "true_online_sarsa_lambda": true_online_sarsa_lambda}


def main(argv: Optional[list[str]] = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--method", choices=sorted(METHODS), default="true_online_sarsa_lambda")
    parser.add_argument("--lam", type=float, default=0.8)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--epsilon", type=float, default=0.1)
    args = parser.parse_args(argv)
    envs = make_envs(args)
    rng = rng_from(args)
    w, coder, returns = METHODS[args.method](
        envs.train, args.episodes, args.lam, args.alpha, args.epsilon, rng=rng
    )
    report(args, envs, "ch12", f"{args.method}_lam{args.lam}", q_policy(w, coder, envs.train.n_actions, rng), returns)


if __name__ == "__main__":
    main()
