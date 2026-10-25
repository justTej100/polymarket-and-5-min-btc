"""Chapters 5 and 6 on the toy env."""

from __future__ import annotations

import numpy as np
import pytest

from rl.chapters import ch04_dp as ch04
from rl.chapters import ch05_monte_carlo as ch05
from rl.chapters import ch06_td as ch06
from rl.core import epsilon_greedy_probs, random_policy, tabular_greedy_policy


def random_policy_value(toy) -> float:
    """Exact start value of the uniform-random policy, from DP."""
    model = toy.transition_model()
    probs = np.zeros((toy.n_states, toy.n_actions))
    for s in range(toy.n_states):
        _, _, position = toy.decode_state(s)
        legal = np.array([True, position == 0, position == 0, position != 0])
        probs[s] = legal / legal.sum()
    return ch04.policy_evaluation(model, probs)[toy.reset().state]


def test_first_visit_mc_prediction_matches_dp(toy):
    v = ch05.first_visit_mc_prediction(toy, random_policy(np.random.default_rng(0)), 4000)
    assert v[toy.reset().state] == pytest.approx(random_policy_value(toy), abs=0.03)


def test_td0_prediction_matches_dp(toy):
    v = ch06.td0_prediction(toy, random_policy(np.random.default_rng(0)), 4000, alpha=0.1)
    assert v[toy.reset().state] == pytest.approx(random_policy_value(toy), abs=0.04)


def test_off_policy_mc_prediction_evaluates_the_target(toy, toy_optimum):
    v_star, q_star = toy_optimum
    target = lambda obs: epsilon_greedy_probs(q_star[obs.state], 0.0, obs.legal)  # noqa: E731
    behaviour = lambda obs: epsilon_greedy_probs(q_star[obs.state], 0.3, obs.legal)  # noqa: E731
    q = ch05.off_policy_mc_prediction(toy, target, behaviour, 3000, rng=np.random.default_rng(0))
    s0 = toy.reset()
    greedy_a = int(np.argmax(target(s0)))
    assert q[s0.state, greedy_a] == pytest.approx(v_star[s0.state], abs=0.05)


@pytest.mark.parametrize(
    "train",
    [
        lambda env, rng: ch05.on_policy_mc_control(env, 3000, 0.1, rng),
        lambda env, rng: ch05.mc_exploring_starts(env, 3000, rng),
        lambda env, rng: ch05.off_policy_mc_control(env, 3000, None, rng),
    ],
    ids=["on_policy", "exploring_starts", "off_policy"],
)
def test_monte_carlo_control_learns(toy, score, train):
    rng = np.random.default_rng(0)
    q, returns = train(toy, rng)
    assert len(returns) == 3000
    assert score(toy, tabular_greedy_policy(q, rng)) > 0.2


@pytest.mark.parametrize("method", sorted(ch06.METHODS))
def test_td_control_learns(toy, score, method):
    rng = np.random.default_rng(0)
    q, _ = ch06.METHODS[method](toy, 3000, 0.1, 0.1, rng)
    assert score(toy, tabular_greedy_policy(q, rng)) > 0.25
