# RL design: Sutton & Barto vs. the 5-minute BTC market

Design decisions for turning this repo into a reinforcement-learning
exploration project. The goal is to try every major method in Sutton & Barto,
*Reinforcement Learning: An Introduction* (2nd ed.), on Polymarket's 5-minute
BTC Up/Down markets.

Decided 2026-12-22. No decisions are open.

---

## 1. Goal

- **It's a learning tour.** Every chapter's methods get implemented and
  compared fairly, including methods we expect to lose (for example tabular DP
  on a coarse model).
- **Success means understanding** why each method wins or fails on this
  market. Making money is not the goal; it's a bar we measure against
  (section 7).

## 2. Scope right now: setup only

- Build the recorder, the environment, the algorithm scaffolding and the
  results-site skeleton.
- **Don't run training** until it's explicitly asked for.

## 3. Relationship to the existing app

- **The live board stays.** It becomes the evaluation harness.
- Trained policies plug in as ordinary `Strategy` classes
  (`evaluate(snapshot, history) -> Signal`, see `polymarket/strategies/base.py`).
  Each one gets a paper bankroll and a leaderboard row next to the 9
  rule-based baselines.
- Training code lives in the `rl/` package, separate from the server.

## 4. Real money

- **Paper trading only.** RL agents must never be selectable for copy trading.
- **Prerequisite:** before the recorder runs on Render, the security fixes from
  the repo audit must land, because the app will be public there. They are:
  - check the Origin of WebSocket connections;
  - require a token before accepting copy-trading config;
  - stop sending the wallet address and order log to every browser;
  - make RL strategies ineligible for copy trading.

## 5. The MDP

| Element | Decision |
| --- | --- |
| Episode | One 5-minute window. Episodic task, γ = 1 |
| Time step | **1 second**, so 300 steps per episode. Configurable, so coarser steps (e.g. 10s) can be compared |
| Actions | `hold`, `buy_up`, `buy_down`, `close`. At most **one fixed-size unit** held at a time |
| Reward | Cash flows from fills, plus a $1 / $0 payout per share when the window resolves. The episode return is the window's P&L |
| Terminal | Window close: any open position settles at resolution |

### State features

Tabular chapters use a discretised subset. The function-approximation
chapters (9–13) can use all of them.

- **Core:**
  - the gap (spot − strike), normalised by recent realised volatility;
  - seconds remaining;
  - current position: flat, long UP, or long DOWN.
- **Order book:** UP and DOWN best bid and ask, and the spread.
- **Momentum and volatility:** recent BTC returns over several lookbacks, and
  realised volatility.
- **Excluded:** ETH cross-market features. ETH is still recorded, so this
  can be revisited without losing data.

Note: at 1-second resolution, tabular methods need coarse time buckets. That
tension is the motivation for tile coding in chapter 9.

### Fills and costs

- **Buys** fill at the recorded best ask; **sells** at the recorded best bid.
- **Fee:** Polymarket's taker fee, `fee = fee_rate × p × (1 − p)` per share,
  with `fee_rate = 0.05` for BTC up/down markets (docs.polymarket.com, Dec
  2026). Both `--fee-rate` and an extra `--slippage` are configurable.
- Fill sizes ignore order-book depth (one fixed unit).

### Model, for model-based chapters

- **An empirical tabular model.** Discretise the state, then count transitions
  and rewards from recorded windows to estimate p(s′, r | s, a).
- DP (chapter 4) plans on this model. Dyna (chapter 8) learns it online.
- No parametric market simulator.

## 6. Data

- **Source:** live recording only, with no historical backfill. That's about
  288 windows a day.
- **Recorder:**
  - runs on **Render**, always on;
  - saves one consolidated snapshot per second for each window: Chainlink
    BTC, strike, UP/DOWN bid and ask, seconds remaining;
  - logs gaps, and flags or drops partial windows.
- **Storage: Cloudflare R2.**
  - **How:** the recorder buffers the current window in memory and uploads it
    as one compressed file when the window closes. That's 288 files a day.
  - **Access:** through R2's S3-compatible API (`boto3`), with the bucket name
    and keys set as environment variables on Render.
  - **Cost:** about 8.6k uploads a month (the free plan allows 1M), well within
    the 10 GB of free storage, and downloads are free.
  - **Training:** the replay environment downloads window files and loads them
    straight into NumPy.
  - **Accepted trade-offs:**
    - no SQL queries;
    - a window interrupted mid-way is lost (partial windows are dropped anyway).
  - **Unchanged:** the board's existing signal-history tables stay on
    SQLite/Neon as they are today.
  - **Ruled out:**
    - **Cloudflare D1:** a database, not file storage. Its free plan's write
      limit is too low for one row per second, and it's awkward to reach from
      outside Cloudflare Workers.
    - **Neon** for ticks: whole-window files fit episode replay better than
      rows.
- **While data accumulates:** a small **toy environment** is used only to
  check that each algorithm learns. Results from it are never reported.

## 7. Evaluation

- **Chronological split:** train on the oldest windows, tune on a validation
  block, and report **once** on a held-out later block.
- Then the best agents run **live** on the board against the 9 rule-based
  baselines (paper trading).
- **"Beating the market" means:**
  - positive net P&L after fees on the held-out test block;
  - a bootstrap confidence interval that excludes zero;
  - and ahead of the best of the 9 rule-based baselines on the same windows.

## 8. Methods by chapter

Background on each chapter, and how it applies to this market, is on the
[project site](https://justtej100.github.io/polymarket-and-5-min-btc/) (source in `site/index.html`).

| Ch | Methods | Notes |
| --- | --- | --- |
| 2 | ε-greedy, UCB, gradient bandit | Contextual entry decision at window open (enter UP / DOWN / skip) |
| 3–4 | Policy evaluation, policy iteration, value iteration | On the empirical tabular model |
| 5 | On-policy MC control (first-visit, ε-soft); off-policy MC with importance sampling | Off-policy learns from the 9 rule strategies' logged behaviour |
| 6 | Sarsa, Q-learning, Expected Sarsa, Double Q-learning | Tabular |
| 7 | n-step Sarsa, n-step tree backup, Q(σ) | |
| 8 | Dyna-Q, Dyna-Q+, prioritized sweeping, MCTS / rollout planning | On the learned or empirical model |
| 9–10 | Tile coding; linear semi-gradient Sarsa (episodic); differential semi-gradient Sarsa | Average-reward variant (ch. 10) is an aside, since the main task is episodic |
| 11 | Off-policy semi-gradient, Gradient-TD (TDC / GTD2), Emphatic TD | Behaviour data from the baselines |
| 12 | TD(λ), Sarsa(λ), True Online Sarsa(λ) | Credit assignment over 300 steps |
| 13 | REINFORCE, REINFORCE with baseline, one-step actor-critic, actor-critic with traces | Softmax policy on linear features; a small net only if needed |

Chapters 14–17 (psychology, neuroscience, applications, frontiers) aren't
implemented.

## 9. Tooling

- **Written from scratch in NumPy,** following the book's pseudocode.
- A Gymnasium-style environment interface (`reset()` / `step(action)`), with
  no RL libraries.
- PyTorch only if a chapter 13 actor-critic genuinely needs a neural network.

## 10. Deliverables

- **`rl/chapters/chXX_*.py`:** one reproducible training script per chapter, plus a
  shared evaluation module (held-out P&L, bootstrap CIs, baseline comparison).
- **Static results site (main home for results):** a paper-style site on
  **GitHub Pages**, built from saved results files rather than the live server.
  Layout modelled on
  [canada-riding-classifier](https://justtej100.github.io/canada-riding-classifier/).
- **`/rl` page on the board:** secondary, a live view of RL agents against the
  baselines.

## 11. Repo layout

The data folder sits at the repo root, separate from both the app and `rl/`.

```
polymarket-and-5-min-btc/
├── docs/
│   └── DESIGN.md              # this file
├── data/                      # recorded market data, shared by the app and rl/
│   ├── window.py              # the window file format (gzipped columnar JSON)
│   ├── r2_store.py            # upload/list/download window files on R2
│   ├── dataset.py             # load windows, chronological train/val/test split
│   └── cache/                 # local copies of R2 window files (gitignored)
├── polymarket/                # existing live app, kept as the evaluation harness
│   ├── server.py              # + Origin check, token-gated copy config
│   ├── engine/                # runner, paper trading, copy trading (RL blocked)
│   ├── feed/
│   │   └── recorder.py        # 1s snapshots, one file per window uploaded to R2
│   ├── strategies/
│   │   └── rl_policy.py       # (later) wraps a trained RL policy as a Strategy
│   └── static/                # board UI (+ /rl page)
├── rl/                        # the Sutton & Barto package
│   ├── core.py                # action selection and episode loops
│   ├── approx.py              # tile coding for chapters 9-13
│   ├── cli.py                 # shared --env/--episodes flags and reporting
│   ├── results.py             # writes rl/results/<chapter>/<method>.json
│   ├── publish.py             # copies results into site/data/results.json
│   ├── env/
│   │   ├── core.py            # actions, observations, legality
│   │   ├── market_env.py      # reset()/step() replay over recorded windows
│   │   ├── toy_env.py         # tiny env for checking each algorithm learns
│   │   ├── features.py        # gap/vol, time, position, book, momentum
│   │   ├── discretize.py      # discrete states for the tabular chapters
│   │   └── fills.py           # bid/ask fills + configurable fee
│   ├── model/
│   │   └── empirical.py       # counted p(s', r | s, a) for DP and Dyna
│   ├── chapters/              # one module per chapter: ch02_bandits.py ... ch13_policy_gradient.py
│   ├── eval/
│   │   ├── metrics.py         # held-out P&L, bootstrap confidence intervals
│   │   └── baselines.py       # the 9 rule strategies replayed on the same windows
│   └── results/               # saved JSON results that feed the site
├── site/                      # static paper-style results site (GitHub Pages)
│   ├── index.html             # the paper: background per chapter + results table
│   ├── assets/
│   └── data/                  # results copied from rl/results/
├── tests/
└── .github/workflows/
    ├── ci.yml
    └── pages.yml              # publishes site/ to GitHub Pages
```

## 12. Setup plan

1. Security fixes from the audit (section 4).
2. Tick recorder writing per-window files to Cloudflare R2 (section 6).
3. The `rl/` package:
   - replay environment over recorded windows;
   - fee setting;
   - chronological split;
   - toy environment.
4. Per-chapter algorithm scaffolding and the shared evaluation module.
5. Static results-site skeleton for GitHub Pages.

Steps 1–4 are done: every chapter's methods are implemented and checked on
the toy env by the test suite, with no training on real data yet. Step 5 has a
first version: `site/` holds the paper page with background for every
chapter, and its results table fills in from `rl.publish`. Still to come:
`polymarket/strategies/rl_policy.py`, once there is a trained policy worth
putting on the board.
