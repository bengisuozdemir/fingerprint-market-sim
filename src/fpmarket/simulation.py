"""Run the repeated market and the Monte Carlo experiment around it."""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pandas as pd

from fpmarket.config import SimConfig
from fpmarket.consumers import choose, generate_consumers
from fpmarket.information import draw_signals
from fpmarket.retailers import Retailer

RETAILER_NAMES = ("A", "B", "C")


def tier_assignments(cfg: SimConfig) -> list[tuple[int, ...]]:
    """Which tier index each retailer gets. Rotation separates firm effects from data effects."""
    n = len(RETAILER_NAMES)
    if cfg.rotate_tiers:
        return list(permutations(range(n)))
    return [tuple(range(n))]


def run_single(cfg: SimConfig, seed: int, assignment: tuple[int, ...] = (0, 1, 2)) -> pd.DataFrame:
    """One market run. Returns one row per retailer per round."""
    rng = np.random.default_rng(seed)
    pool = generate_consumers(cfg, rng)

    retailers = []
    for name, tier_idx in zip(RETAILER_NAMES, assignment, strict=True):
        tier = cfg.tiers[tier_idx]
        retailers.append(
            Retailer(
                name,
                tier,
                draw_signals(pool.x, tier, rng),
                markup=cfg.initial_markup,
                owned=np.zeros(pool.size, dtype=bool),
            )
        )

    n_visit = max(1, int(cfg.visitors_per_round * pool.size))
    # What each retailer believes its rivals charge. Round 0: everyone at the mean WTP.
    last_avg = np.full(len(retailers), cfg.wtp_mean)
    rows = []
    for t in range(cfg.n_rounds):
        idx = rng.choice(pool.size, size=n_visit, replace=False)
        prices = np.column_stack(
            [r.quote(idx, cfg, np.delete(last_avg, k)) for k, r in enumerate(retailers)]
        )
        choice = choose(pool.wtp[idx], prices, cfg.choice_noise, rng)
        last_avg = prices.mean(axis=0)

        for k, r in enumerate(retailers):
            bought = choice == k
            n_sold = int(bought.sum())
            revenue = float(prices[bought, k].sum())
            gross = revenue - n_sold * cfg.unit_cost
            data_cost = r.data_cost(idx, cfg)
            cs = float((pool.wtp[idx][bought] - prices[bought, k]).sum())
            rows.append(
                {
                    "seed": seed,
                    "assignment": "-".join(cfg.tiers[i].name for i in assignment),
                    "round": t,
                    "retailer": r.name,
                    "tier": r.tier.name,
                    "visitors": n_visit,
                    "sold": n_sold,
                    "avg_price": float(prices[:, k].mean()),
                    "revenue": revenue,
                    "gross_profit": gross,
                    "data_cost": data_cost,
                    "net_profit": gross - data_cost,
                    "consumer_surplus": cs,
                    "markup": r.markup,
                }
            )
            r.update(n_sold / n_visit, cfg)

    return pd.DataFrame(rows)


def run_monte_carlo(cfg: SimConfig) -> pd.DataFrame:
    """All seeds x all tier assignments. Seeds are paired across assignments."""
    frames = []
    for s in range(cfg.n_seeds):
        seed = cfg.base_seed + s
        for assignment in tier_assignments(cfg):
            frames.append(run_single(cfg, seed, assignment))
    return pd.concat(frames, ignore_index=True)
