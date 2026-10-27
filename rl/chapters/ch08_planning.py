"""Chapter 8 -- Planning and learning with tabular methods.

Learn a model from real windows and use it to imagine extra experience.
The book states Dyna-Q for deterministic environments; the market is
stochastic, so the model here is the count-based EmpiricalModel and planning
samples from it (the generalisation the book suggests in 8.2 and 8.4).

    dyna_q                 direct RL + model learning + n planning updates (8.2)
    dyna_q_plus            adds a kappa * sqrt(tau) exploration bonus for
                           pairs not tried in a long time (8.3)
    prioritized_sweeping   expected updates ordered by error size, pushed
                           back through predecessors (8.4)
    mcts_policy            decision-time planning: UCT Monte Carlo tree search
                           over a model at every step (8.11)

Background: https://justtej100.github.io/polymarket-and-5-min-btc/#ch8
"""

from __future__ import annotations

import heapq
import itertools
import math
from typing import Optional

import numpy as np

from ..cli import base_parser, make_envs, report, rng_from
from ..core import Policy, epsilon_greedy, masked, tabular_greedy_policy
from ..env.core import Env, Observation
from ..model.empirical import EmpiricalModel, TableModel


def _max_q(q: np.ndarray, s: int) -> float:
    return float(q[s].max())


def dyna_q(
    env: Env,
    episodes: int,
    planning_steps: int = 10,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    kappa: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, list[float], EmpiricalModel]:
    """kappa > 0 turns this into Dyna-Q+ (bonus added during planning only)."""
    rng = rng or np.random.default_rng()
    q = np.zeros((env.n_states, env.n_actions))
    model = EmpiricalModel(env.n_states, env.n_actions)
    last_tried = np.zeros((env.n_states, env.n_actions))
    clock = 0
    returns = []
    for _ in range(episodes):
        obs, done, total = env.reset(), False, 0.0
        while not done:
            s = obs.state
            a = epsilon_greedy(q[s], epsilon, rng, obs.legal)
            obs2, r, done, _ = env.step(a)
            total += r
            # (d) direct RL
            target = r + (0.0 if done else masked(q[obs2.state], obs2.legal).max())
            q[s, a] += alpha * (target - q[s, a])
            # (e) model learning
            model.update(s, a, r, obs2.state, done)
            clock += 1
            last_tried[s, a] = clock
            # (f) planning
            pairs = model.observed_pairs()
            for _ in range(planning_steps):
                ps, pa = pairs[int(rng.integers(len(pairs)))]
                sampled = model.sample(ps, pa, rng)
                assert sampled is not None
                pr, ps2, pdone = sampled
                if kappa:
                    pr += kappa * math.sqrt(clock - last_tried[ps, pa])
                ptarget = pr + (0.0 if pdone else _max_q(q, ps2))
                q[ps, pa] += alpha * (ptarget - q[ps, pa])
            obs = obs2
        returns.append(total)
    return q, returns, model


def dyna_q_plus(
    env: Env,
    episodes: int,
    planning_steps: int = 10,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    kappa: float = 1e-3,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, list[float], EmpiricalModel]:
    return dyna_q(env, episodes, planning_steps, alpha, epsilon, kappa, rng)


def prioritized_sweeping(
    env: Env,
    episodes: int,
    planning_steps: int = 10,
    alpha: float = 0.5,
    epsilon: float = 0.1,
    theta: float = 1e-4,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, list[float], EmpiricalModel]:
    """Uses expected updates over the learned distribution, so the step size
    can be large (alpha = 1 is a full expected backup)."""
    rng = rng or np.random.default_rng()
    q = np.zeros((env.n_states, env.n_actions))
    model = EmpiricalModel(env.n_states, env.n_actions)
    queue: list[tuple[float, int, int, int]] = []
    tie = itertools.count()
    returns = []

    def expected_target(s: int, a: int) -> float:
        return sum(p * (r + (0.0 if d else _max_q(q, s2))) for p, s2, r, d in model.transitions(s, a))

    def push(s: int, a: int) -> None:
        priority = abs(expected_target(s, a) - q[s, a])
        if priority > theta:
            heapq.heappush(queue, (-priority, next(tie), s, a))

    for _ in range(episodes):
        obs, done, total = env.reset(), False, 0.0
        while not done:
            s = obs.state
            a = epsilon_greedy(q[s], epsilon, rng, obs.legal)
            obs2, r, done, _ = env.step(a)
            total += r
            model.update(s, a, r, obs2.state, done)
            push(s, a)
            for _ in range(planning_steps):
                if not queue:
                    break
                _, _, ps, pa = heapq.heappop(queue)
                q[ps, pa] += alpha * (expected_target(ps, pa) - q[ps, pa])
                for bs, ba, _r in model.predecessors(ps):
                    push(bs, ba)
            obs = obs2
        returns.append(total)
    return q, returns, model


class _Node:
    __slots__ = ("visits", "value_sum", "children")

    def __init__(self) -> None:
        self.visits = 0
        self.value_sum: dict[int, float] = {}
        self.children: dict[int, int] = {}  # action -> visit count


def mcts_policy(
    model: EmpiricalModel | TableModel,
    simulations: int = 200,
    max_depth: int = 50,
    c: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> Policy:
    """UCT over the model's states. The tree is keyed by (depth, state) and
    rebuilt at every decision; rollouts beyond the tree use random known
    actions. Actions the model has never seen in a state are not considered."""
    rng = rng or np.random.default_rng()

    def known_actions(s: int, legal: Optional[tuple] = None) -> list[int]:
        acts = [a for a in range(model.n_actions) if model.known(s, a)]
        if legal is not None:
            acts = [a for a in acts if legal[a]]
        return acts

    def rollout(s: int, depth: int) -> float:
        total = 0.0
        while depth < max_depth:
            acts = known_actions(s)
            if not acts:
                break
            sampled = model.sample(s, int(rng.choice(acts)), rng)
            r, s, done = sampled  # type: ignore[misc]
            total += r
            depth += 1
            if done:
                break
        return total

    def act(obs: Observation) -> int:
        root_actions = known_actions(obs.state, obs.legal)
        if not root_actions:
            return 0
        tree: dict[tuple[int, int], _Node] = {}

        def simulate(s: int, depth: int, allowed: list[int]) -> float:
            node = tree.setdefault((depth, s), _Node())
            if depth >= max_depth or not allowed:
                return 0.0
            untried = [a for a in allowed if a not in node.children]
            if untried:
                a = int(rng.choice(untried))
                r, s2, done = model.sample(s, a, rng)  # type: ignore[misc]
                g = r + (0.0 if done else rollout(s2, depth + 1))
            else:
                def ucb(a: int) -> float:
                    n_a = node.children[a]
                    return node.value_sum[a] / n_a + c * math.sqrt(math.log(node.visits) / n_a)

                a = max(allowed, key=ucb)
                r, s2, done = model.sample(s, a, rng)  # type: ignore[misc]
                g = r + (0.0 if done else simulate(s2, depth + 1, known_actions(s2)))
            node.visits += 1
            node.children[a] = node.children.get(a, 0) + 1
            node.value_sum[a] = node.value_sum.get(a, 0.0) + g
            return g

        for _ in range(simulations):
            simulate(obs.state, 0, root_actions)
        root = tree[(0, obs.state)]
        return max(root.children, key=lambda a: root.children[a])

    return act


METHODS = {"dyna_q": dyna_q, "dyna_q_plus": dyna_q_plus, "prioritized_sweeping": prioritized_sweeping}


def main(argv: Optional[list[str]] = None) -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--method", choices=sorted(METHODS) + ["mcts"], default="dyna_q")
    parser.add_argument("--planning-steps", type=int, default=10)
    parser.add_argument("--simulations", type=int, default=200)
    args = parser.parse_args(argv)
    envs = make_envs(args)
    rng = rng_from(args)
    if args.method == "mcts":
        # Learn the model from random behaviour, then plan at decision time.
        model = EmpiricalModel(envs.train.n_states, envs.train.n_actions)
        model.collect(envs.train, args.episodes, rng)
        report(args, envs, "ch08", "mcts", mcts_policy(model, args.simulations, rng=rng), [])
        return
    q, returns, _ = METHODS[args.method](envs.train, args.episodes, args.planning_steps, rng=rng)
    report(args, envs, "ch08", args.method, tabular_greedy_policy(q, rng), returns)


if __name__ == "__main__":
    main()
