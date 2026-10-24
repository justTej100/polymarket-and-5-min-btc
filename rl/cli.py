"""Command-line plumbing shared by every chapter's main().

    --env toy      the synthetic market (checks the algorithm learns)
    --env market   recorded windows from data/cache, split chronologically;
                   trains on the train block, evaluates on val (or test with
                   --final, which should be run once per method)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .env.fills import FeeModel
from .env.market_env import MarketEnv
from .env.toy_env import ToyMarketEnv


@dataclass
class Envs:
    train: object
    evaluate: Optional[MarketEnv]  # None for the toy env
    kind: str


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--env", choices=("toy", "market"), default="toy")
    parser.add_argument("--episodes", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step-seconds", type=int, default=1, help="market env decision interval")
    parser.add_argument("--fee-rate", type=float, default=FeeModel().fee_rate)
    parser.add_argument("--slippage", type=float, default=0.0)
    parser.add_argument("--final", action="store_true", help="evaluate on the held-out test block")
    parser.add_argument("--save", action="store_true", help="write rl/results/<chapter>/<method>.json")
    return parser


def make_envs(args: argparse.Namespace) -> Envs:
    if args.env == "toy":
        return Envs(ToyMarketEnv(seed=args.seed), None, "toy")

    from data.dataset import chronological_split, load_windows

    windows = load_windows()
    if len(windows) < 20:
        raise SystemExit(
            f"only {len(windows)} complete windows in data/cache -- "
            "run `uv run python -m data.r2_store` to download recordings first"
        )
    split = chronological_split(windows)
    fees = FeeModel(fee_rate=args.fee_rate, slippage=args.slippage)
    held_out = split.test if args.final else split.val
    return Envs(
        train=MarketEnv(split.train, args.step_seconds, fees, seed=args.seed),
        evaluate=MarketEnv(held_out, args.step_seconds, fees, seed=args.seed),
        kind="market",
    )


def rng_from(args: argparse.Namespace) -> np.random.Generator:
    return np.random.default_rng(args.seed)


def report(
    args: argparse.Namespace,
    envs: Envs,
    chapter: str,
    method: str,
    policy,
    returns: list[float],
    extra: Optional[dict] = None,
) -> dict:
    """Evaluates a trained policy, prints a summary, optionally saves results.

    Toy env: mean return of the policy over 2,000 fresh episodes.
    Market env: per-window P&L on the held-out block, judged against the
    rule-based baselines with the three-part bar from docs/DESIGN.md.
    """
    from .core import run_episode
    from .eval.baselines import baseline_pnl
    from .eval.metrics import judge, window_pnl
    from .results import save_results, smooth

    payload: dict = {
        "env": envs.kind,
        "episodes": len(returns),
        "learning_curve": smooth(returns),
        "args": {k: v for k, v in vars(args).items()},
        **(extra or {}),
    }
    if envs.evaluate is None:
        scores = [run_episode(envs.train, policy).total_return for _ in range(2_000)]
        payload["evaluation"] = {"mean_return": float(np.mean(scores)), "episodes": len(scores)}
        print(f"{chapter}/{method}: mean return {np.mean(scores):+.4f} over {len(scores)} toy episodes")
    else:
        pnl = window_pnl(envs.evaluate, policy)
        verdict = judge(pnl, baseline_pnl(envs.evaluate))
        payload["evaluation"] = {
            "split": "test" if args.final else "val",
            "windows": int(pnl.size),
            "pnl_per_window": pnl,
            **verdict.to_dict(),
        }
        a = verdict.agent
        print(
            f"{chapter}/{method}: {a.mean:+.4f}/window [{a.low:+.4f}, {a.high:+.4f}] on "
            f"{pnl.size} {'test' if args.final else 'val'} windows; best baseline "
            f"{verdict.best_baseline}; beats market: {verdict.beats_market}"
        )
    if args.save:
        path = save_results(chapter, method, payload)
        print(f"saved {path}")
    return payload
