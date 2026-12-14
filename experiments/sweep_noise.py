"""Sensitivity sweep: how does net profit per tier change with the noisy tier's sigma?

Usage: python experiments/sweep_noise.py configs/pilot.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from fpmarket import load_config, run_monte_carlo
from fpmarket.metrics import summarize_by_tier

SIGMAS = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]


def main(config_path: str) -> None:
    rows = []
    for sigma in SIGMAS:
        cfg = load_config(config_path)  # fresh copy each time
        for t in cfg.tiers:
            if t.name == "noisy":
                t.noise_sigma = sigma
        summary = summarize_by_tier(run_monte_carlo(cfg))
        summary["sigma_noisy"] = sigma
        rows.append(summary)
        print(f"sigma={sigma} done")

    df = pd.concat(rows, ignore_index=True)
    out = Path("results") / "sweep_noise"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    for tier, g in df.groupby("tier"):
        ax.errorbar(
            g["sigma_noisy"],
            g["net_profit"],
            yerr=g["net_profit_ci"],
            label=tier,
            capsize=3,
            marker="o",
        )
    ax.set_xlabel("Noise of the 'noisy' tier (sigma)")
    ax.set_ylabel("Net profit per run")
    ax.legend(title="Tier")
    fig.tight_layout()
    fig.savefig(out / "net_profit_vs_sigma.png", dpi=150)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/pilot.yaml")
