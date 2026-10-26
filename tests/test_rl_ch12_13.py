"""Chapters 12 and 13 on the toy env."""

from __future__ import annotations

import numpy as np
import pytest

from rl.approx import state_tiles
from rl.chapters import ch09_10_approx as ch09
from rl.chapters import ch12_traces as ch12
from rl.chapters import ch13_policy_gradient as ch13
from rl.core import tabular_greedy_policy


def test_td_lambda_prediction_finds_v_pi(toy, toy_optimum):
    v_star, q_star = toy_optimum
    policy = tabular_greedy_policy(q_star, np.random.default_rng(0))
    w, coder = ch12.semi_gradient_td_lambda(toy, policy, 2500)
    assert float(w[state_tiles(coder, toy.reset())].sum()) == pytest.approx(v_star[toy.reset().state], abs=0.06)


@pytest.mark.parametrize("method", sorted(ch12.METHODS))
def test_trace_control_learns(toy, score, method):
    rng = np.random.default_rng(0)
    w, coder, _ = ch12.METHODS[method](toy, 3000, rng=rng)
    assert score(toy, ch09.q_policy(w, coder, toy.n_actions, rng)) > 0.2


def test_accumulating_traces_also_learn(toy, score):
    rng = np.random.default_rng(0)
    w, coder, _ = ch12.sarsa_lambda(toy, 3000, replacing=False, rng=rng)
    assert score(toy, ch09.q_policy(w, coder, toy.n_actions, rng)) > 0.2


def test_softmax_gradient_sums_to_zero(toy):
    policy = ch13.SoftmaxPolicy(ch13.tile_coder_for(toy), toy.n_actions)
    policy.theta[:] = np.random.default_rng(0).normal(size=policy.theta.size)
    obs = toy.reset()
    _, values = policy.grad_log(obs, 1)
    assert values.sum() == pytest.approx(0.0, abs=1e-9)  # sum over actions of (1[a=b] - pi(b))
    assert policy.probs(obs).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("method", sorted(ch13.METHODS))
def test_policy_gradient_learns(toy, score, method):
    rng = np.random.default_rng(0)
    policy, returns = ch13.METHODS[method](toy, 3000, rng=rng)
    assert len(returns) == 3000
    assert score(toy, policy.greedy_policy(rng)) > 0.2
