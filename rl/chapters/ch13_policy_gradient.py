"""Chapter 13 -- Policy gradient methods.

Learn the policy directly: a softmax over linear action preferences
h(s, a) = theta . x(s, a), with tile-coded x (rl/approx.py) and illegal
actions masked out. For a softmax-linear policy

    grad ln pi(a|s) = x(s, a) - sum_b pi(b|s) x(s, b)

    reinforce                   Monte Carlo policy gradient (13.3)
    reinforce_with_baseline     subtracts a learned v(s) (13.4)
    one_step_actor_critic       TD error as the critic's signal (13.5)
    actor_critic_traces         actor and critic with eligibility traces (13.5)

gamma = 1, so the book's gamma^t factors are all 1.

Background: https://justtej100.github.io/polymarket-and-5-min-btc/#ch13
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..approx import TileCoder, all_action_tiles, state_tiles, tile_coder_for
from ..cli import base_parser, make_envs, report, rng_from
from ..core import Policy, greedy, run_episode, softmax
from ..env.core import Env, Observation


class SoftmaxPolicy:
    def __init__(self, coder: TileCoder, n_actions: int) -> None:
        self.coder = coder
        self.n_actions = n_actions
        self.theta = np.zeros(coder.size)

    def tiles(self, obs: Observation) -> list[np.ndarray]:
        return all_action_tiles(self.coder, obs, self.n_actions)

    def probs(self, obs: Observation, tiles: Optional[list[np.ndarray]] = None) -> np.ndarray:
        tiles = tiles if tiles is not None else self.tiles(obs)
        prefs = np.array([self.theta[idx].sum() for idx in tiles])
        return softmax(prefs, obs.legal)

    def sample(self, obs: Observation, rng: np.random.Generator) -> int:
        return int(rng.choice(self.n_actions, p=self.probs(obs)))

    def grad_log(self, obs: Observation, action: int) -> tuple[np.ndarray, np.ndarray]:
        """(indices, values) of the sparse gradient of ln pi(action|obs)."""
        tiles = self.tiles(obs)
        pi = self.probs(obs, tiles)
        indices = np.concatenate(tiles)
        values = np.concatenate(
            [np.full(len(idx), (1.0 if b == action else 0.0) - pi[b]) for b, idx in enumerate(tiles)]
        )
        return indices, values

    def step(self, obs: Observation, action: int, scale: float) -> None:
        indices, values = self.grad_log(obs, action)
        np.add.at(self.theta, indices, scale * values)

    def greedy_policy(self, rng: np.random.Generator) -> Policy:
        def act(obs: Observation) -> int:
            return greedy(np.log(np.maximum(self.probs(obs), 1e-300)), rng, obs.legal)

        return act

    def stochastic_policy(self, rng: np.random.Generator) -> Policy:
        return lambda obs: self.sample(obs, rng)


def reinforce(
    env: Env, episodes: int, alpha: float = 0.05, baseline_alpha: Optional[float] = None,
    rng: Optional[np.random.Generator] = None, coder: Optional[TileCoder] = None,
) -> tuple[SoftmaxPolicy, list[float]]:
    """baseline_alpha=None -> plain REINFORCE; a float -> with a v(s) baseline."""
    rng = rng or np.random.default_rng()
    coder = coder or tile_coder_for(env)
    policy = SoftmaxPolicy(coder, env.n_actions)
    v = np.zeros(coder.size)
    a_step = alpha / coder.n_tilings
    returns = []
    for _ in range(episodes):
        episode = run_episode(env, policy.stochastic_policy(rng))
        rewards = [st.reward for st in episode.steps]
        g_to_go = np.cumsum(rewards[::-1])[::-1]
        for st, g in zip(episode.steps, g_to_go):
            signal = g
            if baseline_alpha is not None:
                idx = state_tiles(coder, st.obs)
                delta = g - v[idx].sum()
                v[idx] += baseline_alpha / coder.n_tilings * delta
                signal = delta
            policy.step(st.obs, st.action, a_step * signal)
        returns.append(episode.total_return)
    return policy, returns


def reinforce_with_baseline(env, episodes, alpha=0.05, baseline_alpha=0.1, rng=None, coder=None):
    return reinforce(env, episodes, alpha, baseline_alpha, rng, coder)


def one_step_actor_critic(
    env: Env, episodes: int, alpha_theta: float = 0.05, alpha_w: float = 0.1,
    rng: Optional[np.random.Generator] = None, coder: Optional[TileCoder] = None,
) -> tuple[SoftmaxPolicy, list[float]]:
    rng = rng or np.random.default_rng()
    coder = coder or tile_coder_for(env)
    policy = SoftmaxPolicy(coder, env.n_actions)
    w = np.zeros(coder.size)
    t_step, w_step = alpha_theta / coder.n_tilings, alpha_w / coder.n_tilings
    returns = []
    for _ in range(episodes):
        obs, done, total = env.reset(), False, 0.0
        while not done:
            a = policy.sample(obs, rng)
            obs2, r, done, _ = env.step(a)
            total += r
            idx = state_tiles(coder, obs)
            delta = r + (0.0 if done else w[state_tiles(coder, obs2)].sum()) - w[idx].sum()
            w[idx] += w_step * delta
            policy.step(obs, a, t_step * delta)
            obs = obs2
        returns.append(total)
    return policy, returns


def actor_critic_traces(
    env: Env, episodes: int, lam_theta: float = 0.8, lam_w: float = 0.8,
    alpha_theta: float = 0.05, alpha_w: float = 0.1,
    rng: Optional[np.random.Generator] = None, coder: Optional[TileCoder] = None,
) -> tuple[SoftmaxPolicy, list[float]]:
    rng = rng or np.random.default_rng()
    coder = coder or tile_coder_for(env)
    policy = SoftmaxPolicy(coder, env.n_actions)
    w = np.zeros(coder.size)
    t_step, w_step = alpha_theta / coder.n_tilings, alpha_w / coder.n_tilings
    returns = []
    for _ in range(episodes):
        z_theta = np.zeros(coder.size)
        z_w = np.zeros(coder.size)
        obs, done, total = env.reset(), False, 0.0
        while not done:
            a = policy.sample(obs, rng)
            obs2, r, done, _ = env.step(a)
            total += r
            idx = state_tiles(coder, obs)
            delta = r + (0.0 if done else w[state_tiles(coder, obs2)].sum()) - w[idx].sum()
            z_w *= lam_w
            z_w[idx] += 1.0
            z_theta *= lam_theta
            g_idx, g_val = policy.grad_log(obs, a)
            np.add.at(z_theta, g_idx, g_val)
            w += w_step * delta * z_w
            policy.theta += t_step * delta * z_theta
            obs = obs2
        returns.append(total)
    return policy, returns


METHODS = {
    "reinforce": reinforce,
    "reinforce_baseline": reinforce_with_baseline,
    "actor_critic": one_step_actor_critic,
    "actor_critic_traces": actor_critic_traces,
}


def main(argv: Optional[list[str]] = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--method", choices=sorted(METHODS), default="actor_critic")
    parser.add_argument("--stochastic", action="store_true", help="evaluate the stochastic policy")
    args = parser.parse_args(argv)
    envs = make_envs(args)
    rng = rng_from(args)
    policy, returns = METHODS[args.method](envs.train, args.episodes, rng=rng)
    act = policy.stochastic_policy(rng) if args.stochastic else policy.greedy_policy(rng)
    report(args, envs, "ch13", args.method, act, returns)


if __name__ == "__main__":
    main()
