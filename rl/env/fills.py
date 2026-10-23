"""Fill prices and trading costs.

Buys fill at the recorded best ask, sells at the recorded best bid, both for
one share. Polymarket charges takers a fee on BTC up/down markets of

    fee = shares * fee_rate * p * (1 - p)

so it peaks at 50c and vanishes near 0c / $1 (docs.polymarket.com/trading/fees;
rate 0.05 for BTC 5- and 15-minute markets as of Dec 2026 -- check the live
page before trusting results that hinge on it). Every order here is a taker
order. `slippage` is an extra per-share cost on both sides for sensitivity runs.
"""

from __future__ import annotations

from dataclasses import dataclass

POLYMARKET_BTC_UPDOWN_FEE_RATE = 0.05


@dataclass(frozen=True)
class FeeModel:
    fee_rate: float = POLYMARKET_BTC_UPDOWN_FEE_RATE
    slippage: float = 0.0

    def fee(self, price: float) -> float:
        return self.fee_rate * price * (1.0 - price)

    def buy_cost(self, ask: float) -> float:
        """Dollars paid for one share at `ask`."""
        return ask + self.fee(ask) + self.slippage

    def sell_proceeds(self, bid: float) -> float:
        """Dollars received for one share at `bid`."""
        return bid - self.fee(bid) - self.slippage


NO_FEES = FeeModel(fee_rate=0.0, slippage=0.0)
