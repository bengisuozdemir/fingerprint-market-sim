"""One-parameter sensitivity sweep.

Examples
  # E2: data quality of the noisy tier
  python experiments/sweep.py configs/pilot.yaml --tier noisy --field noise_sigma \
      --values 0.25 0.5 1 1.5 2 3
  # E3: data price of the accurate tier
  python experiments/sweep.py configs/pilot.yaml --tier accurate --field data_fee \
      --values 0 2 4 6 8 10
  # E4: wrong fingerprint links in the accurate tier
  python experiments/sweep.py configs/pilot.yaml --tier accurate --field p_wrong_link \
      --values 0 0.1 0.2 0.3 0.5
  # top-level parameter (no --tier)
  python experiments/sweep.py configs/pilot.yaml --field privacy_cost --values 0 0.5 1 2

Writes results/sweep-<field>/summary.csv and a plot of net profit and consumer surplus.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from fpmarket import load_config, run_monte_carlo
from fpmarket.metrics import market_totals, summarize_by_tier


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--field", required=True)
    ap.add_argument("--tier", help="tier name; omit for a top-level SimConfig field")
    ap.add_argument("--values", nargs="+", type=float, required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    by_tier, market = [], []
    for v in args.values:
        cfg = load_config(args.config)  # fresh copy every time
        if args.tier:
            tier = next(t for t in cfg.tiers if t.name == args.tier)
            setattr(tier, args.field, v)
        else:
            setattr(cfg, args.field, v)
        df = run_monte_carlo(cfg)
        s = summarize_by_tier(df, burn_in=cfg.burn_in_rounds)
        s["value"] = v
        by_tier.append(s)
        m = market_totals(df, burn_in=cfg.burn_in_rounds).mean(numeric_only=True).to_frame().T
        m["value"] = v
        market.append(m)
        print(f"{args.field}={v} done")

    label = f"{args.tier}.{args.field}" if args.tier else args.field
    out = Path(args.out) / f"sweep-{label}"
    out.mkdir(parents=True, exist_ok=True)
    tiers = pd.concat(by_tier, ignore_index=True)
    mkt = pd.concat(market, ignore_index=True)
    tiers.to_csv(out / "summary_by_tier.csv", index=False)
    mkt.to_csv(out / "market.csv", index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for tier, g in tiers.groupby("tier"):
        a1.errorbar(
            g["value"], g["net_profit"], yerr=g["net_profit_ci"], label=tier, capsize=3, marker="o"
        )
    a1.set_xlabel(label)
    a1.set_ylabel("Net profit per run")
    a1.legend(title="Tier")
    a2.plot(mkt["value"], mkt["consumer_surplus"], marker="o", color="black")
    a2.set_xlabel(label)
    a2.set_ylabel("Total consumer surplus per run")
    fig.tight_layout()
    fig.savefig(out / "sweep.png", dpi=150)
    print(
        tiers[
            [
                "value",
                "tier",
                "gross_profit_vs_none",
                "gross_profit_vs_none_ci",
                "net_profit_vs_none",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
