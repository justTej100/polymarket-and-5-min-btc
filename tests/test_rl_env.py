"""The RL environments, model and evaluation, no network."""

from __future__ import annotations

import numpy as np
import pytest

from rl.core import random_policy, run_episode
from rl.env.core import BUY_DOWN, BUY_UP, CLOSE, FLAT, HOLD, LONG_UP
from rl.env.discretize import Discretizer
from rl.env.features import FEATURE_NAMES, F, window_arrays
from rl.env.fills import NO_FEES, FeeModel
from rl.env.market_env import MarketEnv
from rl.env.toy_env import ToyMarketEnv
from rl.eval.baselines import baseline_pnl, flat_policy
from rl.eval.metrics import bootstrap_mean, judge, window_pnl
from rl.model.empirical import EmpiricalModel


# -- fills ----------------------------------------------------------------------


def test_fee_peaks_at_half_and_vanishes_at_extremes():
    fees = FeeModel(fee_rate=0.05)
    assert fees.fee(0.5) == pytest.approx(0.0125)
    assert fees.fee(0.0) == 0 and fees.fee(1.0) == 0
    assert fees.buy_cost(0.5) == pytest.approx(0.5125)
    assert fees.sell_proceeds(0.5) == pytest.approx(0.4875)


# -- features -------------------------------------------------------------------


def test_features_shape_and_no_lookahead(make_record):
    record = make_record(seed=3)
    arrays = window_arrays(record)
    assert arrays.features.shape == (300, len(FEATURE_NAMES))
    assert np.isfinite(arrays.features).all()
    assert arrays.features[0, F["time_frac"]] == 1.0

    # Changing the future must not change features at t=100.
    future = make_record(seed=3)
    future.columns["btc"] = future.columns["btc"][:101] + [1.0e6] * 199
    assert np.allclose(window_arrays(future).features[:101], arrays.features[:101])


def test_discretizer_indices_are_in_range(make_record):
    disc = Discretizer()
    arrays = window_arrays(make_record())
    for t in range(0, 300, 7):
        for position in range(3):
            assert 0 <= disc.index(arrays.features[t], position) < disc.n_states


# -- market env -----------------------------------------------------------------


def test_buy_and_hold_pays_settlement(make_record):
    record = make_record(seed=1)
    env = MarketEnv([record], fees=NO_FEES)
    obs = env.reset(window_index=0)
    total = 0.0
    obs, r, done, _ = env.step(BUY_UP)
    total += r
    assert r == pytest.approx(-0.52) and obs.position == LONG_UP
    while not done:
        obs, r, done, _ = env.step(HOLD)
        total += r
    expected = 1.0 - 0.52 if record.outcome == "UP" else -0.52
    assert total == pytest.approx(expected)


def test_round_trip_costs_spread_plus_fees(make_record):
    env = MarketEnv([make_record()], fees=FeeModel(fee_rate=0.05))
    env.reset(window_index=0)
    _, r_buy, _, _ = env.step(BUY_UP)
    _, r_sell, _, _ = env.step(CLOSE)
    assert r_buy + r_sell == pytest.approx(-(0.04 + 0.05 * 0.52 * 0.48 + 0.05 * 0.48 * 0.52))


def test_illegal_actions_become_hold(make_record):
    env = MarketEnv([make_record(missing_up_ask_at=(0,))], fees=NO_FEES)
    obs = env.reset(window_index=0)
    assert not obs.legal[BUY_UP] and not obs.legal[CLOSE]
    obs, r, _, info = env.step(BUY_UP)
    assert info["illegal"] and r == 0 and obs.position == FLAT


def test_step_seconds_sets_episode_length(make_record):
    env = MarketEnv([make_record()], step_seconds=10)
    episode = run_episode(env, lambda obs: HOLD, {"window_index": 0})
    assert len(episode.steps) == 30 == env.decisions_per_episode


# -- toy env --------------------------------------------------------------------


def test_toy_model_matches_sampled_dynamics():
    env = ToyMarketEnv(seed=0)
    model = env.transition_model()
    for s in range(env.n_states):
        for a in range(env.n_actions):
            assert sum(p for p, *_ in model[s][a]) == pytest.approx(1.0)

    # Monte Carlo check of one (s, a): expected reward of buying UP at gap +2, t=6.
    s = env.state_index(6, 2, FLAT)
    exact = sum(p * r for p, _, r, _ in model[s][BUY_UP])
    samples = []
    for _ in range(4000):
        env.reset(start_state=s)
        _, r, _, _ = env.step(BUY_UP)
        samples.append(r)
    assert np.mean(samples) == pytest.approx(exact, abs=0.03)


# -- empirical model ------------------------------------------------------------


def test_empirical_model_converges_to_true_model():
    env = ToyMarketEnv(seed=1)
    rng = np.random.default_rng(1)
    model = EmpiricalModel(env.n_states, env.n_actions)
    model.collect(env, 3000, rng)
    s = env.state_index(0, 0, FLAT)
    true = {(s2, d): p for p, s2, _, d in env.transition_model()[s][BUY_UP]}
    learned = {(s2, d): p for p, s2, _, d in model.transitions(s, BUY_UP)}
    assert learned.keys() == true.keys()
    for key in true:
        assert learned[key] == pytest.approx(true[key], abs=0.06)
    r, s2, done = model.sample(s, BUY_UP, rng)
    assert r == pytest.approx(-env.ask)


# -- evaluation -----------------------------------------------------------------


def test_bootstrap_interval_brackets_the_mean():
    values = np.random.default_rng(0).normal(0.1, 1.0, 2000)
    ci = bootstrap_mean(values)
    assert ci.low < ci.mean < ci.high
    assert ci.excludes_zero()


def test_judge_requires_beating_the_best_baseline():
    rng = np.random.default_rng(0)
    agent = rng.normal(0.05, 0.1, 500)
    weak = {"flat": np.zeros(500)}
    strong = {"flat": np.zeros(500), "great": agent + 0.05}
    assert judge(agent, weak).beats_market
    verdict = judge(agent, strong)
    assert verdict.best_baseline == "great" and not verdict.beats_market


def test_baselines_and_flat_policy_run_on_recorded_windows(make_record):
    env = MarketEnv([make_record(index=i) for i in range(3)])
    assert np.all(window_pnl(env, flat_policy) == 0)
    results = baseline_pnl(env)
    assert len(results) == 11
    assert all(v.shape == (3,) and np.isfinite(v).all() for v in results.values())


def test_random_policy_only_takes_legal_actions(make_record):
    env = MarketEnv([make_record(missing_up_ask_at=tuple(range(0, 300, 2)))])
    policy = random_policy(np.random.default_rng(0))
    obs = env.reset(window_index=0)
    done = False
    while not done:
        obs, _, done, info = env.step(policy(obs))
        assert not info["illegal"]


def test_buy_down_side_symmetry():
    env = ToyMarketEnv(seed=2)
    env.reset(start_state=env.state_index(7, -3, FLAT))
    _, r, done, _ = env.step(BUY_DOWN)
    assert done and r == pytest.approx(1.0 - env.ask)
