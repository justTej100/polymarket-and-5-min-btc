# rl: Sutton & Barto vs. the 5-minute BTC market

Every major method from *Reinforcement Learning: An Introduction* (2nd ed.),
implemented from scratch in NumPy against Polymarket's 5-minute BTC Up/Down
markets. Design decisions: [docs/DESIGN.md](../docs/DESIGN.md). Background
for every chapter (the idea, how it maps onto this market, what to watch for)
and the results are on the [project site](https://justtej100.github.io/polymarket-and-5-min-btc/), built from `site/`.

## Status

Everything is set up, and nothing has been trained on real data yet. The
tests check every algorithm on the toy env (`uv run pytest`); real results
wait for recorded windows.

## Layout

| Path | What it is |
| --- | --- |
| `env/core.py` | The MDP contract: actions, observations, legality |
| `env/market_env.py` | Replay env, one recorded window per episode |
| `env/toy_env.py` | Synthetic market with a known model, for checking algorithms |
| `env/features.py` | Gap z-score, time left, quotes, momentum, volatility |
| `env/discretize.py` | Discrete states for the tabular chapters |
| `env/fills.py` | Bid/ask fills and Polymarket's taker fee |
| `model/empirical.py` | Count-based p(s', r \| s, a) for DP and planning |
| `eval/metrics.py` | Held-out P&L, bootstrap CIs, the "beats the market" bar |
| `eval/baselines.py` | The 9 rule strategies replayed in the env |
| `approx.py` | Tile coding for chapters 9–13 |
| `chapters/` | One module per chapter |
| `results/` | Saved results JSON for the static results site |

| Chapter | Module | Methods |
| --- | --- | --- |
| 2 | `ch02_bandits` | ε-greedy, UCB, gradient bandit |
| 3–4 | `ch04_dp` | policy evaluation, policy iteration, value iteration |
| 5 | `ch05_monte_carlo` | first-visit prediction, exploring starts, on-policy control, off-policy prediction and control |
| 6 | `ch06_td` | TD(0), Sarsa, Q-learning, Expected Sarsa, Double Q-learning |
| 7 | `ch07_nstep` | n-step TD, n-step Sarsa, tree backup, Q(σ) |
| 8 | `ch08_planning` | Dyna-Q, Dyna-Q+, prioritized sweeping, MCTS |
| 9–10 | `ch09_10_approx` | gradient MC, semi-gradient TD(0), semi-gradient Sarsa, n-step, differential Sarsa |
| 11 | `ch11_off_policy` | off-policy TD(0), GTD2, TDC, emphatic TD |
| 12 | `ch12_traces` | TD(λ), Sarsa(λ), true online Sarsa(λ) |
| 13 | `ch13_policy_gradient` | REINFORCE (± baseline), actor-critic (one-step and with traces) |

## Running

```bash
# Toy env: does the algorithm learn?
uv run python -m rl.chapters.ch06_td --method q_learning --episodes 5000

# Recorded data: download windows from R2, then train and evaluate on val
uv run python -m data.r2_store
uv run python -m rl.chapters.ch06_td --env market --method q_learning --save

# Once per method, when it's final: evaluate on the held-out test block
uv run python -m rl.chapters.ch06_td --env market --method q_learning --final --save
```

Common flags: `--episodes`, `--seed`, `--step-seconds` (decision interval),
`--fee-rate`, `--slippage`, `--save`.
