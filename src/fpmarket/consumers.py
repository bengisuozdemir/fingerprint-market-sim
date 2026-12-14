"""Synthetic consumers and their purchase decision."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fpmarket.config import SimConfig


@dataclass
class ConsumerPool:
    x: np.ndarray  # latent attribute X_i ~ N(0, 1)
    wtp: np.ndarray  # willingness to pay

    @property
    def size(self) -> int:
        return self.x.size


def generate_consumers(cfg: SimConfig, rng: np.random.Generator) -> ConsumerPool:
    x = rng.standard_normal(cfg.n_consumers)
    wtp = cfg.wtp_mean + cfg.wtp_scale * x
    return ConsumerPool(x=x, wtp=wtp)


def choose(
    wtp: np.ndarray,
    prices: np.ndarray,
    noise: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Multinomial logit choice with an outside option.

    wtp has shape (n,), prices has shape (n, k) for k sellers.
    Returns an int array of shape (n,): index of the chosen seller, or -1 for no purchase.
    """
    surplus = wtp[:, None] - prices  # (n, k)
    utilities = np.concatenate([np.zeros((wtp.size, 1)), surplus], axis=1)
    if noise > 0:
        utilities = utilities + noise * rng.gumbel(size=utilities.shape)
    return utilities.argmax(axis=1) - 1
