"""Chapter 2 -- Multi-armed bandits.

The market as a contextual bandit: at one fixed decision time in each window,
pick an arm -- skip, buy UP, or buy DOWN -- and hold to resolution. The
context is the discrete state at that moment; each context keeps its own
action-value estimates (or preferences), so this is the book's "associative
search" (2.9) built from the chapter's methods:

    epsilon_greedy   sample-average or constant-step epsilon-greedy (2.2-2.5)
    ucb              upper-confidence-bound action selection (2.7)
    gradient_bandit  softmax preferences with an average-reward baseline (2.8)

Optimistic initial values (2.6) are epsilon_greedy(initial=...).

Background: https://justtej100.github.io/polymarket-and-5-min-btc/#ch2
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..cli import base_parser, make_envs, report, rng_from
from ..core import Policy, argmax_random, softmax
from ..env.core import BUY_DOWN, BUY_UP, HOLD, Env, Observation

ARMS = (HOLD, BUY_UP, BUY_DOWN)  # skip, UP, DOWN
N_ARMS = len(ARMS)


class EntryBandit:
    """Turns an env into a contextual bandit with one decision per episode."""

    def __init__(self, env: Env, decide_at: int) -> None:
        self.env = env
        self.decide_at = decide_at
        self.n_contexts = env.n_states
        self._obs: Optional[Observation] = None

    def context(self) -> int:
        obs = self.env.reset()
        done = False
        while obs.t < self.decide_at and not done:
            obs, _, done, _ = self.env.step(HOLD)
        self._obs = obs
        return obs.state

    def legal_arms(self) -> np.ndarray:
        assert self._obs is not None
        return np.array([self._obs.legal[a] for a in ARMS])

    def pull(self, arm: int) -> float:
        """Takes the arm, holds to the end, returns the window P&L."""
        obs, total, done = self._obs, 0.0, False
        assert obs is not None
        action = ARMS[arm] if obs.legal[ARMS[arm]] else HOLD
        _, reward, done, _ = self.env.step(action)
        total += reward
        while not done:
            _, reward, done, _ = self.env.step(HOLD)
            total += reward
        return total


@dataclass
class BanditResult:
    values: np.ndarray  # (contexts, arms): Q estimates or preferences
    rewards: list[float]
    counts: np.ndarray


def _masked_argmax(values: np.ndarray, legal: np.ndarray, rng: np.random.Generator) -> int:
    return argmax_random(np.where(legal, values, -np.inf), rng)


def epsilon_greedy(
    bandit: EntryBandit,
    steps: int,
    epsilon: float = 0.1,
    alpha: Optional[float] = None,
    initial: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> BanditResult:
    """alpha=None -> sample averages (2.4); a float -> constant step size (2.5)."""
    rng = rng or np.random.default_rng()
    q = np.full((bandit.n_contexts, N_ARMS), initial, dtype=float)
    n = np.zeros((bandit.n_contexts, N_ARMS))
    rewards = []
    for _ in range(steps):
        c = bandit.context()
        legal = bandit.legal_arms()
        if rng.random() < epsilon:
            arm = int(rng.choice(np.flatnonzero(legal)))
        else:
            arm = _masked_argmax(q[c], legal, rng)
        r = bandit.pull(arm)
        n[c, arm] += 1
        step = (1.0 / n[c, arm]) if alpha is None else alpha
        q[c, arm] += step * (r - q[c, arm])
        rewards.append(r)
    return BanditResult(q, rewards, n)


def ucb(
    bandit: EntryBandit,
    steps: int,
    c: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> BanditResult:
    """A_t = argmax Q(a) + c sqrt(ln t / N(a)); untried arms first."""
    rng = rng or np.random.default_rng()
    q = np.zeros((bandit.n_contexts, N_ARMS))
    n = np.zeros((bandit.n_contexts, N_ARMS))
    rewards = []
    for _ in range(steps):
        ctx = bandit.context()
        legal = bandit.legal_arms()
        untried = np.flatnonzero(legal & (n[ctx] == 0))
        if untried.size:
            arm = int(rng.choice(untried))
        else:
            t = n[ctx].sum()
            bonus = c * np.sqrt(np.log(t) / n[ctx])
            arm = _masked_argmax(q[ctx] + bonus, legal, rng)
        r = bandit.pull(arm)
        n[ctx, arm] += 1
        q[ctx, arm] += (r - q[ctx, arm]) / n[ctx, arm]
        rewards.append(r)
    return BanditResult(q, rewards, n)


def gradient_bandit(
    bandit: EntryBandit,
    steps: int,
    alpha: float = 0.1,
    use_baseline: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> BanditResult:
    """Softmax over preferences H; H += alpha (R - baseline)(1[a] - pi)."""
    rng = rng or np.random.default_rng()
    h = np.zeros((bandit.n_contexts, N_ARMS))
    n = np.zeros((bandit.n_contexts, N_ARMS))
    baseline = np.zeros(bandit.n_contexts)
    visits = np.zeros(bandit.n_contexts)
    rewards = []
    for _ in range(steps):
        ctx = bandit.context()
        legal = bandit.legal_arms()
        pi = softmax(h[ctx], legal)
        arm = int(rng.choice(N_ARMS, p=pi))
        r = bandit.pull(arm)
        n[ctx, arm] += 1
        visits[ctx] += 1
        ref = baseline[ctx] if use_baseline else 0.0
        one_hot = np.zeros(N_ARMS)
        one_hot[arm] = 1.0
        h[ctx] += alpha * (r - ref) * (one_hot - pi) * legal
        baseline[ctx] += (r - baseline[ctx]) / visits[ctx]
        rewards.append(r)
    return BanditResult(h, rewards, n)


def entry_policy(values: np.ndarray, decide_at: int, rng: np.random.Generator) -> Policy:
    """Env policy: hold until decide_at, take the best arm once, then hold."""
    decided: dict[str, bool] = {"done": False}

    def act(obs: Observation) -> int:
        if obs.t < decide_at:
            decided["done"] = False
            return HOLD
        if decided["done"]:
            return HOLD
        decided["done"] = True
        legal = np.array([obs.legal[a] for a in ARMS])
        return ARMS[_masked_argmax(values[obs.state], legal, rng)]

    return act


METHODS = {"epsilon_greedy": epsilon_greedy, "ucb": ucb, "gradient_bandit": gradient_bandit}


def main(argv: Optional[list[str]] = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--method", choices=sorted(METHODS), default="ucb")
    parser.add_argument("--decide-at", type=int, default=None, help="toy: step; market: second")
    args = parser.parse_args(argv)
    envs = make_envs(args)
    rng = rng_from(args)
    decide_at = args.decide_at if args.decide_at is not None else (2 if envs.kind == "toy" else 60)
    result = METHODS[args.method](EntryBandit(envs.train, decide_at), args.episodes, rng=rng)
    report(
        args,
        envs,
        "ch02",
        args.method,
        entry_policy(result.values, decide_at, rng),
        result.rewards,
        {"decide_at": decide_at},
    )


if __name__ == "__main__":
    main()
