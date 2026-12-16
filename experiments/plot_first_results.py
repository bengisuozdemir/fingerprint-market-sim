"""Figure for docs/results-2026-12-16.md, built from the sweep outputs in results/.

Run the sweeps listed in that note first, then: python experiments/plot_first_results.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

COLORS = {"none": "#257de0", "noisy": "#f47230", "accurate": "#00b894"}  # fixed per tier
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def end_label(ax, x, y, text, color):
    ax.plot(x, y, "o", ms=6, color=color, mec="white", mew=2)
    ax.annotate(
        text, (x, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT
    )


def main() -> None:
    diff = pd.read_csv("results/sweep-choice_noise/summary_by_tier.csv")
    fee = pd.read_csv("results/sweep-accurate.data_fee/summary_by_tier.csv")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # A: gross profit relative to the no-data retailer, by market differentiation
    g = diff.pivot(index="value", columns="tier", values="gross_profit")
    rel = 100 * (g.div(g["none"], axis=0) - 1)
    a1.axhline(0, color=COLORS["none"], linewidth=2, label="none (baseline)")
    for tier in ("noisy", "accurate"):
        a1.plot(
            rel.index,
            rel[tier],
            color=COLORS[tier],
            linewidth=2,
            marker="o",
            ms=5,
            mec="white",
            mew=1.5,
            label=tier,
        )
    a1.set_xlabel("Taste noise b (higher = more differentiated sellers)", color=MUTED)
    a1.set_ylabel("Gross profit vs. no-data retailer (%)", color=MUTED)
    a1.set_title("A. Data adds almost no gross profit", loc="left", fontsize=11, color=TEXT)
    a1.set_xlim(0.5, rel.index[-1] + 0.5)
    style(a1)

    # B: net profit when the accurate tier's fee changes
    for tier in ("none", "noisy", "accurate"):
        t = fee[fee["tier"] == tier]
        a2.errorbar(
            t["value"],
            t["net_profit"] / 1000,
            yerr=t["net_profit_ci"] / 1000,
            color=COLORS[tier],
            linewidth=2,
            marker="o",
            ms=5,
            mec="white",
            mew=1.5,
            capsize=0,
            label=tier,
        )
        end_label(a2, t["value"].iloc[-1], t["net_profit"].iloc[-1] / 1000, tier, COLORS[tier])
    a2.set_xlabel("Fee per profile for the accurate tier", color=MUTED)
    a2.set_ylabel("Net profit per run (thousands)", color=MUTED)
    a2.set_title(
        "B. Accurate data never pays off at any fee > 0", loc="left", fontsize=11, color=TEXT
    )
    a2.set_xlim(-0.2, 3.7)
    style(a2)

    a1.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper right")
    a2.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower left")
    fig.text(
        0.01,
        0.01,
        "Pilot config: 10,000 consumers, 20 rounds, 10 seeds x 6 tier "
        "rotations, best-response pricing. Error bars: 95% CI.",
        fontsize=8,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = Path("docs/figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "first_results.png", dpi=160)
    print(out / "first_results.png")


if __name__ == "__main__":
    main()
