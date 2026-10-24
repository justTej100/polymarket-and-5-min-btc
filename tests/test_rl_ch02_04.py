"""Chapters 2 and 4 on the toy env (checks the algorithms work, not results)."""

from __future__ import annotations

import numpy as np
import pytest

from rl.chapters import ch02_bandits as ch02
from rl.chapters import ch04_dp as ch04
from rl.core import tabular_greedy_policy
from rl.model.empirical import EmpiricalModel

OPTIMAL_START_VALUE = 0.3368  # value iteration on the default toy env


def test_value_iteration_matches_policy_iteration(toy, toy_optimum):
    v_star, q_star = toy_optimum
    s0 = toy.reset().state
    assert v_star[s0] == pytest.approx(OPTIMAL_START_VALUE, abs=1e-3)
    v_pi, policy, iterations = ch04.policy_iteration(toy.transition_model())
    assert np.allclose(v_pi, v_star, atol=1e-6)
    assert iterations < 20


def test_policy_evaluation_of_greedy_policy_gives_v_star(toy, toy_optimum):
    v_star, q_star = toy_optimum
    v = ch04.policy_evaluation(toy.transition_model(), ch04.greedy_policy_table(q_star))
    assert np.allclose(v, v_star, atol=1e-6)


def test_greedy_dp_policy_earns_the_optimal_value(toy, toy_optimum, score):
    _, q_star = toy_optimum
    assert score(toy, tabular_greedy_policy(q_star, np.random.default_rng(0)), 3000) == pytest.approx(
        OPTIMAL_START_VALUE, abs=0.03
    )


def test_dp_on_an_empirical_model_approaches_the_optimum(toy, score):
    rng = np.random.default_rng(0)
    model = EmpiricalModel(toy.n_states, toy.n_actions)
    model.collect(toy, 3000, rng)
    _, q = ch04.value_iteration(model.as_table())
    assert score(toy, tabular_greedy_policy(q, rng)) > 0.25


@pytest.mark.parametrize("method", sorted(ch02.METHODS))
def test_bandits_learn_a_profitable_entry(toy, score, method):
    rng = np.random.default_rng(0)
    result = ch02.METHODS[method](ch02.EntryBandit(toy, decide_at=2), 3000, rng=rng)
    assert result.counts.sum() == 3000
    assert score(toy, ch02.entry_policy(result.values, 2, rng)) > 0.08  # skipping earns 0
