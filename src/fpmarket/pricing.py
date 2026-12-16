"""Myopic best-response pricing under logit demand.

For a visitor with posterior belief w ~ N(m, s^2) about willingness to pay, a seller
picks the price p on a grid that maximises

    (p - c) * E_w[ P(buy from me | w, p, rival prices) ]

where P is the same multinomial logit with outside option that consumers use
(see consumers.choose). Rivals' prices are not observed for this visitor, so the seller
plugs in each rival's average quote from the previous round. The expectation over w is
taken with Gauss-Hermite quadrature.

This is the per-customer undercutting logic of Thisse and Vives (1988): with
individual information a seller can price each customer against the rival instead of
charging the full estimated willingness to pay.
"""

from __future__ import annotations

import numpy as np

_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(9)  # weight exp(-x^2 / 2)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()

CHUNK = 4096  # visitors per batch, keeps memory bounded for large pools


def best_response_prices(
    mean_w: np.ndarray,
    sd_w: np.ndarray,
    rival_prices: np.ndarray,
    cost: float,
    noise: float,
    grid: np.ndarray,
) -> np.ndarray:
    """Profit-maximising price per visitor.

    mean_w, sd_w: (n,) posterior mean and std. dev. of willingness to pay
    rival_prices: (r,) one representative price per rival
    grid: (G,) candidate prices
    """
    if noise <= 0:
        raise ValueError("best_response pricing needs choice_noise > 0")
    # Logit shares written relative to the unit cost c, which keeps the exponentials small:
    #   P(me) = A / (O + R + A),  A = exp(-(p - c)/b),  O = exp(-(w - c)/b),
    #   R = sum_r exp(-(p_r - c)/b)
    rivals = float(np.exp(-(rival_prices - cost) / noise).sum()) if rival_prices.size else 0.0
    step = grid[1] - grid[0]
    fine = np.linspace(-step, step, 21)
    out = np.empty(mean_w.size)
    for start in range(0, mean_w.size, CHUNK):
        sl = slice(start, start + CHUNK)
        w = mean_w[sl, None] + sd_w[sl, None] * _NODES[None, :]  # (n, K)
        outside = np.exp(np.minimum(-(w - cost) / noise, 700.0)) + rivals  # (n, K)

        def expected_profit(p: np.ndarray, outside: np.ndarray = outside) -> np.ndarray:
            a = np.exp(-(p - cost) / noise)[:, :, None]  # (n, G, 1)
            prob = (a / (outside[:, None, :] + a)) @ _WEIGHTS  # (n, G)
            return (p - cost) * prob

        # Coarse search on the grid, then a finer search around the best grid point.
        n = w.shape[0]
        coarse = np.broadcast_to(grid, (n, grid.size))
        best = coarse[np.arange(n), expected_profit(coarse).argmax(axis=1)]
        cand = np.clip(best[:, None] + fine[None, :], grid[0], grid[-1])
        out[sl] = cand[np.arange(n), expected_profit(cand).argmax(axis=1)]
    return out
