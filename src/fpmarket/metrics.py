"""Summaries of a Monte Carlo run: per-tier outcomes with confidence intervals.

burn_in: the first rounds are a start-up phase in which every seller begins from the same
guess about its rivals' prices. Sales, revenue, gross profit and consumer surplus from those
rounds are dropped. Data costs are always counted in full, because the profiles bought during
the burn-in are a real cost of being in the market.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

FLOW = ["sold", "revenue", "gross_profit", "consumer_surplus"]
RUN_KEYS = ["seed", "assignment"]


def per_run_totals(df: pd.DataFrame, burn_in: int = 0) -> pd.DataFrame:
    """One row = one retailer in one (seed, assignment) run."""
    keys = [*RUN_KEYS, "retailer", "tier"]
    flows = df[df["round"] >= burn_in].groupby(keys)[FLOW].sum()
    costs = df.groupby(keys)["data_cost"].sum()
    totals = flows.join(costs).reset_index()
    totals["net_profit"] = totals["gross_profit"] - totals["data_cost"]
    market_sold = totals.groupby(RUN_KEYS)["sold"].transform("sum")
    totals["market_share"] = np.where(market_sold > 0, totals["sold"] / market_sold, 0.0)
    return totals


def market_totals(df: pd.DataFrame, burn_in: int = 0) -> pd.DataFrame:
    """Whole-market outcomes per run: sales, profits, consumer surplus, average paid price."""
    t = per_run_totals(df, burn_in)
    out = t.groupby(RUN_KEYS)[[*FLOW, "net_profit"]].sum()
    out["avg_paid_price"] = out["revenue"] / out["sold"].clip(lower=1)
    return out.reset_index()


def _ci(vals: np.ndarray, confidence: float) -> float:
    return float(stats.sem(vals) * stats.t.ppf((1 + confidence) / 2, len(vals) - 1))


def summarize_by_tier(df: pd.DataFrame, burn_in: int = 0, confidence: float = 0.95) -> pd.DataFrame:
    """Mean and t-based CI per tier, plus paired differences to the "none" tier.

    The paired columns (*_vs_none) compare tiers within the same run (same consumers, same
    seed), which is the right test for "does this data tier earn more than no data".
    """
    totals = per_run_totals(df, burn_in)
    metrics = ["net_profit", "gross_profit", "data_cost", "market_share", "consumer_surplus"]
    wide = totals.pivot_table(index=RUN_KEYS, columns="tier", values=metrics)
    out = []
    for tier, g in totals.groupby("tier"):
        row = {"tier": tier, "n_runs": len(g)}
        for m in metrics:
            vals = g[m].to_numpy()
            row[m] = vals.mean()
            row[f"{m}_ci"] = _ci(vals, confidence)
        if "none" in wide[metrics[0]].columns:
            for m in ("gross_profit", "net_profit"):
                diff = (wide[(m, tier)] - wide[(m, "none")]).to_numpy()
                row[f"{m}_vs_none"] = diff.mean()
                row[f"{m}_vs_none_ci"] = _ci(diff, confidence) if tier != "none" else 0.0
        out.append(row)
    return pd.DataFrame(out)
