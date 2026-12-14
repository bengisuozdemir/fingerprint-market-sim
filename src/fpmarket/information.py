"""What each retailer can observe about a customer.

The fingerprint itself only links sessions. Here we skip the linkage step and model its
end product directly: a noisy signal Z_i = X_i + eps_i, eps_i ~ N(0, sigma^2).
A more realistic linkage model (wrong or missed matches) would replace `observe`.
"""

from __future__ import annotations

import numpy as np

from fpmarket.config import TierConfig


def draw_signals(x: np.ndarray, tier: TierConfig, rng: np.random.Generator) -> np.ndarray | None:
    """Signals for the whole pool, drawn once (a purchased profile does not change)."""
    if tier.noise_sigma is None:
        return None
    return x + tier.noise_sigma * rng.standard_normal(x.size)


def posterior_mean(z: np.ndarray, sigma: float) -> np.ndarray:
    """E[X | Z] for X ~ N(0, 1) and Z = X + N(0, sigma^2)."""
    return z / (1.0 + sigma**2)
