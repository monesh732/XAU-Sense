"""
Transaction cost model — AI Gold Trading FYP (proposal Section 10.5).

All figures are documented assumptions unless overridden from broker data.
XAUUSD convention: 1.0 lot = 100 troy oz, so a $1.00/oz price move = $100 per lot.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    """Round-trip transaction costs per lot.

    Applied once per completed trade (deducted from gross P&L at exit).
    Values are conservative documented assumptions - label them as such in reports.
    """
    spread_price: float = 0.05      # USD/oz spread cost component
    slippage_price: float = 0.02    # USD/oz slippage component
    commission_per_lot: float = 0.0 # USD per lot round-trip
    # Financing/swap per day per lot (USD). 0 unless reliable broker data available.
    swap_per_day_per_lot: float = 0.0

    def cost_per_lot_roundtrip(self) -> float:
        """USD cost per lot for a round trip (spread + slippage + commission)."""
        return (self.spread_price + self.slippage_price) * 100.0 + self.commission_per_lot

    def swap_cost(self, lots: float, days: int) -> float:
        return self.swap_per_day_per_lot * lots * days


# Predefined alternative cost scenarios for sensitivity analysis (Phase 10.5)
COST_SCENARIOS = {
    "low":    CostModel(spread_price=0.02, slippage_price=0.01, commission_per_lot=0.0),
    "base":   CostModel(spread_price=0.05, slippage_price=0.02, commission_per_lot=0.0),
    "high":   CostModel(spread_price=0.10, slippage_price=0.05, commission_per_lot=5.0),
    "extreme":CostModel(spread_price=0.20, slippage_price=0.10, commission_per_lot=10.0),
}
