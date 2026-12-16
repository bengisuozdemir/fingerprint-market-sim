"""What each retailer can observe about a customer.

The fingerprint itself only links sessions. We model its end product: a noisy signal
Z_i = X_i + eps_i, eps_i ~ N(0, sigma^2), plus two kinds of linkage error:

- wrong link: the retailer receives the signal of another, random consumer
- missed link: no signal at all (stored as NaN, the retailer falls back to the prior)

Retailers do not know which links are wrong. They treat every signal as genuine.
"""

from __future__ import annotations

import numpy as np

from fpmarket.config import TierConfig


def draw_signals(x: np.ndarray, tier: TierConfig, rng: np.random.Generator) -> np.ndarray | None:
    """Signals for the whole pool, drawn once (a purchased profile does not change)."""
    if tier.noise_sigma is None:
        return None
    n = x.size
    source = x.copy()
    if tier.p_wrong_link > 0:
        wrong = rng.random(n) < tier.p_wrong_link
        source[wrong] = x[rng.integers(0, n, size=int(wrong.sum()))]
    z = source + tier.noise_sigma * rng.standard_normal(n)
    if tier.p_missed_link > 0:
        z[rng.random(n) < tier.p_missed_link] = np.nan
    return z


def posterior(z: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of X | Z for X ~ N(0, 1), Z = X + N(0, sigma^2).

    A missing signal (NaN) gives back the prior, mean 0 and variance 1.
    """
    shrink = 1.0 / (1.0 + sigma**2)
    mean = np.where(np.isnan(z), 0.0, z * shrink)
    var = np.where(np.isnan(z), 1.0, sigma**2 * shrink)
    return mean, var


def posterior_mean(z: np.ndarray, sigma: float) -> np.ndarray:
    """E[X | Z]; kept as a small helper for the markup heuristic and tests."""
    return posterior(z, sigma)[0]
