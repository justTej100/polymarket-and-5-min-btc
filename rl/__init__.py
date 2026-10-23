"""Sutton & Barto, chapter by chapter, against Polymarket's 5-minute BTC market.

    rl/env/       -- the MDP: replay env over recorded windows + a toy env
    rl/model/     -- empirical tabular model for DP (ch. 4) and planning (ch. 8)
    rl/eval/      -- held-out P&L, bootstrap CIs, rule-strategy baselines
    rl/chapters/  -- one module per chapter (2-13)
    rl/results/   -- saved results JSON that feeds the static results site

See docs/DESIGN.md for every design decision.
"""
