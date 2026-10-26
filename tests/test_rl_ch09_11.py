"""Chapters 9-11 on the toy env."""

from __future__ import annotations

import numpy as np
import pytest

from rl.approx import state_tiles
from rl.chapters import ch09_10_approx as ch09
from rl.chapters import ch11_off_policy as ch11
from rl.core import epsilon_greedy_probs, tabular_greedy_policy


def start_value(w, coder, env) -> float:
    return float(w[state_tiles(coder, env.reset())].sum())


@pytest.mark.parametrize("method", [ch09.gradient_mc_prediction, ch09.semi_gradient_td0])
def test_linear_prediction_finds_v_pi(toy, toy_optimum, method):
    v_star, q_star = toy_optimum
    policy = tabular_greedy_policy(q_star, np.random.default_rng(0))
    w, coder = method(toy, policy, 2500)
    # Tiles straddle neighbouring gap levels, so some approximation bias is expected.
    assert start_value(w, coder, toy) == pytest.approx(v_star[toy.reset().state], abs=0.1)


@pytest.mark.parametrize(
    "train",
    [
        lambda env, rng: ch09.episodic_semi_gradient_sarsa(env, 3000, rng=rng),
        lambda env, rng: ch09.n_step_semi_gradient_sarsa(env, 3000, rng=rng),
    ],
    ids=["sarsa", "n_step_sarsa"],
)
def test_semi_gradient_control_learns(toy, score, train):
    rng = np.random.default_rng(0)
    w, coder, _ = train(toy, rng)
    assert score(toy, ch09.q_policy(w, coder, toy.n_actions, rng)) > 0.2


def test_differential_sarsa_finds_positive_average_reward(toy, score):
    rng = np.random.default_rng(0)
    w, coder, avg, window_returns = ch09.differential_semi_gradient_sarsa(toy, 3000 * toy.horizon, rng=rng)
    assert avg > 0
    assert len(window_returns) == 3000
    assert score(toy, ch09.q_policy(w, coder, toy.n_actions, rng)) > 0.2


@pytest.fixture
def off_policy_setup(toy, toy_optimum):
    v_star, q_star = toy_optimum
    target = ch11.greedy_target(q_star)
    behaviour = lambda obs: epsilon_greedy_probs(q_star[obs.state], 0.3, obs.legal)  # noqa: E731
    return target, behaviour, v_star[toy.reset().state]


@pytest.mark.parametrize("method, kwargs", [("td0", {"alpha": 0.1}), ("emphatic", {"alpha": 0.05})])
def test_off_policy_td_estimates_target_value(toy, off_policy_setup, method, kwargs):
    target, behaviour, truth = off_policy_setup
    w, coder = ch11.METHODS[method](toy, target, behaviour, 2500, rng=np.random.default_rng(0), **kwargs)
    assert ch11.value_of(w, coder, toy.reset()) == pytest.approx(truth, abs=0.08)


@pytest.mark.parametrize("method", ["gtd2", "tdc"])
def test_gradient_td_moves_towards_target_value(toy, off_policy_setup, method):
    # Gradient-TD is known to learn slowly; check it heads the right way stably.
    target, behaviour, truth = off_policy_setup
    w, coder = ch11.METHODS[method](toy, target, behaviour, 1500, alpha=0.1, beta=0.2, rng=np.random.default_rng(0))
    estimate = ch11.value_of(w, coder, toy.reset())
    assert np.isfinite(w).all()
    assert 0.03 < estimate < truth + 0.1
