"""Chapter 7 -- n-step bootstrapping.

Between TD(0) (n = 1) and Monte Carlo (n = window length): update from n
rewards and then bootstrap. With 300 one-second steps per window, n is the
knob that decides how far credit for a good entry travels back.

    n_step_td_prediction   n-step TD for v_pi (7.1)
    n_step_sarsa           on-policy n-step Sarsa (7.2)
    n_step_tree_backup     off-policy without importance sampling (7.5)
    n_step_q_sigma         unifies the two: sigma = 1 samples (Sarsa-like,
                           with importance sampling), sigma = 0 takes the
                           expectation (tree backup) (7.6)

Episodes are stored whole (at most 300 steps), which keeps the indexing
identical to the book's pseudocode.

Background: https://justtej100.github.io/polymarket-and-5-min-btc/#ch7
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..cli import base_parser, make_envs, report, rng_from
from ..core import Policy, epsilon_greedy, epsilon_greedy_probs, tabular_greedy_policy
from ..env.core import Env


def n_step_td_prediction(env: Env, policy: Policy, episodes: int, n: int = 4, alpha: float = 0.05) -> np.ndarray:
    v = np.zeros(env.n_states)
    for _ in range(episodes):
        obs = env.reset()
        states, rewards = [obs.state], [0.0]
        horizon, t = float("inf"), 0
        while True:
            if t < horizon:
                obs, r, done, _ = env.step(policy(obs))
                states.append(obs.state)
                rewards.append(r)
                if done:
                    horizon = t + 1
            tau = t - n + 1
            if tau >= 0:
                end = int(min(tau + n, horizon))
                g = sum(rewards[tau + 1 : end + 1])
                if tau + n < horizon:
                    g += v[states[tau + n]]
                v[states[tau]] += alpha * (g - v[states[tau]])
            if tau == horizon - 1:
                break
            t += 1
    return v


def n_step_sarsa(
    env: Env,
    episodes: int,
    n: int = 4,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, list[float]]:
    rng = rng or np.random.default_rng()
    q = np.zeros((env.n_states, env.n_actions))
    returns = []
    for _ in range(episodes):
        obs = env.reset()
        states, actions, rewards = [obs.state], [epsilon_greedy(q[obs.state], epsilon, rng, obs.legal)], [0.0]
        horizon, t = float("inf"), 0
        while True:
            if t < horizon:
                obs, r, done, _ = env.step(actions[t])
                states.append(obs.state)
                rewards.append(r)
                if done:
                    horizon = t + 1
                else:
                    actions.append(epsilon_greedy(q[obs.state], epsilon, rng, obs.legal))
            tau = t - n + 1
            if tau >= 0:
                end = int(min(tau + n, horizon))
                g = sum(rewards[tau + 1 : end + 1])
                if tau + n < horizon:
                    g += q[states[tau + n], actions[tau + n]]
                s, a = states[tau], actions[tau]
                q[s, a] += alpha * (g - q[s, a])
            if tau == horizon - 1:
                break
            t += 1
        returns.append(sum(rewards))
    return q, returns


def n_step_tree_backup(
    env: Env,
    episodes: int,
    n: int = 4,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, list[float]]:
    """Behaviour: epsilon-greedy. Target: greedy. No importance sampling."""
    rng = rng or np.random.default_rng()
    q = np.zeros((env.n_states, env.n_actions))
    returns = []
    for _ in range(episodes):
        obs = env.reset()
        observations = [obs]
        actions = [epsilon_greedy(q[obs.state], epsilon, rng, obs.legal)]
        rewards = [0.0]
        horizon, t = float("inf"), 0
        while True:
            if t < horizon:
                obs, r, done, _ = env.step(actions[t])
                observations.append(obs)
                rewards.append(r)
                if done:
                    horizon = t + 1
                else:
                    actions.append(epsilon_greedy(q[obs.state], epsilon, rng, obs.legal))
            tau = t + 1 - n
            if tau >= 0:
                if t + 1 >= horizon:
                    g = rewards[int(horizon)]
                else:
                    nxt = observations[t + 1]
                    g = rewards[t + 1] + epsilon_greedy_probs(q[nxt.state], 0.0, nxt.legal) @ q[nxt.state]
                for k in range(int(min(t, horizon - 1)), tau, -1):
                    ok = observations[k]
                    pi = epsilon_greedy_probs(q[ok.state], 0.0, ok.legal)
                    a_k = actions[k]
                    others = pi @ q[ok.state] - pi[a_k] * q[ok.state, a_k]
                    g = rewards[k] + others + pi[a_k] * g
                s, a = observations[tau].state, actions[tau]
                q[s, a] += alpha * (g - q[s, a])
            if tau == horizon - 1:
                break
            t += 1
        returns.append(sum(rewards))
    return q, returns


def n_step_q_sigma(
    env: Env,
    episodes: int,
    n: int = 4,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    sigma: float = 0.5,
    target_epsilon: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, list[float]]:
    """Off-policy Q(sigma). sigma is the probability of sampling (sigma_t = 1)
    rather than taking the expectation (sigma_t = 0) at each step."""
    rng = rng or np.random.default_rng()
    q = np.zeros((env.n_states, env.n_actions))
    returns = []

    def pi(o):
        return epsilon_greedy_probs(q[o.state], target_epsilon, o.legal)

    def b(o):
        return epsilon_greedy_probs(q[o.state], epsilon, o.legal)

    for _ in range(episodes):
        obs = env.reset()
        observations = [obs]
        actions = [int(rng.choice(env.n_actions, p=b(obs)))]
        rewards, sigmas, rhos = [0.0], [0.0], [1.0]
        horizon, t = float("inf"), 0
        while True:
            if t < horizon:
                obs, r, done, _ = env.step(actions[t])
                observations.append(obs)
                rewards.append(r)
                if done:
                    horizon = t + 1
                else:
                    a2 = int(rng.choice(env.n_actions, p=b(obs)))
                    actions.append(a2)
                    sigmas.append(float(rng.random() < sigma))
                    rhos.append(pi(obs)[a2] / b(obs)[a2])
            tau = t - n + 1
            if tau >= 0:
                g = 0.0
                for k in range(int(min(t + 1, horizon)), tau, -1):
                    if k == horizon:
                        g = rewards[k]
                    else:
                        ok = observations[k]
                        p = pi(ok)
                        v_bar = p @ q[ok.state]
                        a_k = actions[k]
                        weight = sigmas[k] * rhos[k] + (1 - sigmas[k]) * p[a_k]
                        g = rewards[k] + weight * (g - q[ok.state, a_k]) + v_bar
                s, a = observations[tau].state, actions[tau]
                q[s, a] += alpha * (g - q[s, a])
            if tau == horizon - 1:
                break
            t += 1
        returns.append(sum(rewards))
    return q, returns


METHODS = {"n_step_sarsa": n_step_sarsa, "tree_backup": n_step_tree_backup, "q_sigma": n_step_q_sigma}


def main(argv: Optional[list[str]] = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--method", choices=sorted(METHODS), default="n_step_sarsa")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--epsilon", type=float, default=0.1)
    args = parser.parse_args(argv)
    envs = make_envs(args)
    rng = rng_from(args)
    q, returns = METHODS[args.method](envs.train, args.episodes, args.n, args.alpha, args.epsilon, rng=rng)
    report(args, envs, "ch07", f"{args.method}_n{args.n}", tabular_greedy_policy(q, rng), returns)


if __name__ == "__main__":
    main()
