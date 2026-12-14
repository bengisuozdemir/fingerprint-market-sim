"""Rule-based retailers.

Pricing rule: price = max(unit_cost, estimated WTP + markup).
After every round the markup moves up if the retailer sold more than its target
conversion rate, and down otherwise. This is a simple heuristic, not an equilibrium.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fpmarket.config import SimConfig, TierConfig
from fpmarket.information import posterior_mean


@dataclass
class Retailer:
    name: str
    tier: TierConfig
    signals: np.ndarray | None
    markup: float
    history: list[dict] = field(default_factory=list)

    def estimated_wtp(self, idx: np.ndarray, cfg: SimConfig) -> np.ndarray:
        if self.signals is None:
            # No data: everyone gets the population average.
            return np.full(idx.size, cfg.wtp_mean)
        x_hat = posterior_mean(self.signals[idx], self.tier.noise_sigma)
        return cfg.wtp_mean + cfg.wtp_scale * x_hat

    def quote(self, idx: np.ndarray, cfg: SimConfig) -> np.ndarray:
        return np.maximum(cfg.unit_cost, self.estimated_wtp(idx, cfg) + self.markup)

    def per_profile_cost(self, cfg: SimConfig) -> float:
        if self.signals is None:
            return 0.0
        return self.tier.data_fee + cfg.privacy_cost

    def update(self, conversion: float, cfg: SimConfig) -> None:
        if conversion > cfg.target_conversion:
            self.markup += cfg.markup_step
        else:
            self.markup -= cfg.markup_step
