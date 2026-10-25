"""Chapters 7 and 8 on the toy env."""

from __future__ import annotations

import numpy as np
import pytest

from rl.chapters import ch07_nstep as ch07
from rl.chapters import ch08_planning as ch08
from rl.core import random_policy, tabular_greedy_policy
from rl.model.empirical import TableModel


def test_n_step_td_prediction_agrees_with_monte_carlo(toy):
    from rl.chapters.ch05_monte_carlo import first_visit_mc_prediction

    s0 = toy.reset().state
    mc = first_visit_mc_prediction(toy, random_policy(np.random.default_rng(1)), 4000)[s0]
    td = ch07.n_step_td_prediction(toy, random_policy(np.random.default_rng(2)), 4000, n=3, alpha=0.1)[s0]
    assert td == pytest.approx(mc, abs=0.05)


@pytest.mark.parametrize("method", sorted(ch07.METHODS))
def test_n_step_control_learns(toy, score, method):
    rng = np.random.default_rng(0)
    q, _ = ch07.METHODS[method](toy, 3000, 3, 0.1, 0.1, rng=rng)
    assert score(toy, tabular_greedy_policy(q, rng)) > 0.2


@pytest.mark.parametrize("method", sorted(ch08.METHODS))
def test_planning_methods_learn_fast(toy, score, method):
    rng = np.random.default_rng(0)
    q, returns, model = ch08.METHODS[method](toy, 800, 10, rng=rng)
    assert len(model.observed_pairs()) > 0
    assert score(toy, tabular_greedy_policy(q, rng)) > 0.2


def test_mcts_on_the_true_model_plays_well(toy, score):
    policy = ch08.mcts_policy(TableModel(toy.transition_model()), simulations=80, rng=np.random.default_rng(0))
    assert score(toy, policy, 150) > 0.15
