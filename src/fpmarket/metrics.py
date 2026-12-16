"""Summaries of a Monte Carlo run: per-tier outcomes with confidence intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def per_run_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Sum each run over rounds, so one row = one retailer in one (seed, assignment) run."""
    keys = ["seed", "assignment", "retailer", "tier"]
    totals = df.groupby(keys, as_index=False)[
        ["sold", "revenue", "gross_profit", "data_cost", "net_profit", "consumer_surplus"]
    ].sum()
    market_sold = totals.groupby(["seed", "assignment"])["sold"].transform("sum")
    totals["market_share"] = np.where(market_sold > 0, totals["sold"] / market_sold, 0.0)
    return totals


def market_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Whole-market outcomes per run: total sales, profits, consumer surplus, average paid price."""
    g = df.groupby(["seed", "assignment"])
    out = g[["sold", "revenue", "gross_profit", "net_profit", "consumer_surplus"]].sum()
    out["avg_paid_price"] = out["revenue"] / out["sold"].clip(lower=1)
    return out.reset_index()


def summarize_by_tier(df: pd.DataFrame, confidence: float = 0.95) -> pd.DataFrame:
    """Mean and t-based confidence interval of each outcome, grouped by information tier."""
    totals = per_run_totals(df)
    metrics = ["net_profit", "gross_profit", "data_cost", "market_share", "consumer_surplus"]
    out = []
    for tier, g in totals.groupby("tier"):
        row = {"tier": tier, "n_runs": len(g)}
        for m in metrics:
            vals = g[m].to_numpy()
            mean = vals.mean()
            half = stats.sem(vals) * stats.t.ppf((1 + confidence) / 2, len(vals) - 1)
            row[m] = mean
            row[f"{m}_ci"] = half
        out.append(row)
    return pd.DataFrame(out)
