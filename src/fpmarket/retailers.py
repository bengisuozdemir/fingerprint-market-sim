"""Retailers and their pricing rules.

Two rules are available (SimConfig.pricing):

- "best_response": per visitor, maximise expected profit given the posterior on WTP and
  the rivals' average prices from the previous round (see pricing.py).
- "markup": price = max(unit_cost, estimated WTP + markup), markup moves up or down
  depending on last round's conversion. Kept only to compare with the first pilot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fpmarket.config import SimConfig, TierConfig
from fpmarket.information import posterior
from fpmarket.pricing import best_response_prices


@dataclass
class Retailer:
    name: str
    tier: TierConfig
    signals: np.ndarray | None
    markup: float = 0.0
    owned: np.ndarray | None = None  # profiles already paid for (fee_basis="per_profile")
    history: list[dict] = field(default_factory=list)

    @property
    def has_data(self) -> bool:
        return self.signals is not None

    def belief(self, idx: np.ndarray, cfg: SimConfig) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and std. dev. of willingness to pay for the visitors in idx."""
        if not self.has_data:
            mean_x = np.zeros(idx.size)
            var_x = np.ones(idx.size)
        else:
            mean_x, var_x = posterior(self.signals[idx], self.tier.noise_sigma)
        return cfg.wtp_mean + cfg.wtp_scale * mean_x, cfg.wtp_scale * np.sqrt(var_x)

    def quote(self, idx: np.ndarray, cfg: SimConfig, rival_prices: np.ndarray) -> np.ndarray:
        mean_w, sd_w = self.belief(idx, cfg)
        if cfg.pricing == "markup":
            return np.maximum(cfg.unit_cost, mean_w + self.markup)
        if cfg.pricing != "best_response":
            raise ValueError(f"unknown pricing rule {cfg.pricing!r}")

        grid = np.linspace(cfg.unit_cost, cfg.wtp_mean + 4 * cfg.wtp_scale, cfg.price_grid_size)
        if not self.has_data:
            # Same belief for everyone: solve once, charge everyone the same price.
            p = best_response_prices(
                mean_w[:1], sd_w[:1], rival_prices, cfg.unit_cost, cfg.choice_noise, grid
            )
            return np.full(idx.size, p[0])
        return best_response_prices(
            mean_w, sd_w, rival_prices, cfg.unit_cost, cfg.choice_noise, grid
        )

    def data_cost(self, idx: np.ndarray, cfg: SimConfig) -> float:
        """Fees and privacy cost for pricing the visitors in idx with data."""
        if not self.has_data:
            return 0.0
        privacy = idx.size * cfg.privacy_cost
        if cfg.fee_basis == "per_visit":
            return idx.size * self.tier.data_fee + privacy
        if cfg.fee_basis != "per_profile":
            raise ValueError(f"unknown fee_basis {cfg.fee_basis!r}")
        new = idx[~self.owned[idx]]
        self.owned[new] = True
        return new.size * self.tier.data_fee + privacy

    def update(self, conversion: float, cfg: SimConfig) -> None:
        """Only the markup heuristic learns between rounds; best response re-solves each round."""
        if cfg.pricing != "markup":
            return
        if conversion > cfg.target_conversion:
            self.markup += cfg.markup_step
        else:
            self.markup -= cfg.markup_step
