"""Figure for docs/results-2026-12-16.md, built from outputs in results/.

Needs: experiments/monopoly_control.py, the pilot run (fpmarket run configs/pilot.yaml) and the
choice_noise sweep. Then: python experiments/plot_first_results.py
"""

from __future__ import annotations

import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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


def pct_vs_none(summary: pd.DataFrame) -> pd.DataFrame:
    base = summary.loc[summary["tier"] == "none", "gross_profit"].iloc[0]
    s = summary.set_index("tier")
    return pd.DataFrame(
        {
            "pct": 100 * s["gross_profit_vs_none"] / base,
            "ci": 100 * s["gross_profit_vs_none_ci"] / base,
        }
    )


def main() -> None:
    mono = pd.read_csv("results/monopoly_control/summary.csv").set_index("tier")
    pilot = pd.read_csv(sorted(glob.glob("results/pilot-*/summary_by_tier.csv"))[-1])
    comp = pct_vs_none(pilot)
    diff = pd.read_csv("results/sweep-choice_noise/summary_by_tier.csv")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1, 1.25]})

    # A: same data, with and without rivals
    tiers = ["noisy", "accurate"]
    x = np.arange(2)
    width = 0.36
    for i, tier in enumerate(tiers):
        vals = [mono.loc[tier, "gross_vs_none_pct"], comp.loc[tier, "pct"]]
        errs = [mono.loc[tier, "ci_pct"], comp.loc[tier, "ci"]]
        pos = x + (i - 0.5) * width
        a1.bar(pos, vals, width - 0.04, color=COLORS[tier], label=f"{tier} data", zorder=2)
        a1.errorbar(pos, vals, yerr=errs, fmt="none", ecolor=TEXT, elinewidth=1, zorder=3)
        for xp, v, e in zip(pos, vals, errs, strict=True):
            a1.annotate(
                f"{v:+.1f}%",
                (xp, max(v, 0) + e),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=TEXT,
            )
    a1.axhline(0, color=MUTED, linewidth=1)
    a1.set_xticks(x, ["Monopoly\n(no rivals)", "Three competing\nretailers"])
    a1.set_ylabel("Gross profit vs. no-data seller (%)", color=MUTED)
    a1.set_title(
        "A. Data is valuable alone, not against rivals", loc="left", fontsize=11, color=TEXT
    )
    a1.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper right")
    style(a1)

    # B: competitive market, all differentiation levels
    for tier in tiers:
        rows = []
        for v, g in diff.groupby("value"):
            p = pct_vs_none(g)
            rows.append((v, p.loc[tier, "pct"], p.loc[tier, "ci"]))
        r = pd.DataFrame(rows, columns=["b", "pct", "ci"])
        a2.fill_between(
            r["b"],
            r["pct"] - r["ci"],
            r["pct"] + r["ci"],
            color=COLORS[tier],
            alpha=0.15,
            linewidth=0,
        )
        a2.plot(
            r["b"],
            r["pct"],
            color=COLORS[tier],
            linewidth=2,
            marker="o",
            ms=5,
            mec="white",
            mew=1.5,
            label=f"{tier} data",
        )
    a2.axhline(0, color=COLORS["none"], linewidth=2, label="no data (baseline)")
    a2.set_ylim(-3, 3)
    a2.set_xlabel("Taste noise b (higher = more differentiated sellers)", color=MUTED)
    a2.set_ylabel("Gross profit vs. no-data retailer (%)", color=MUTED)
    a2.set_title(
        "B. No measurable gain at any differentiation level", loc="left", fontsize=11, color=TEXT
    )
    a2.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper right")
    style(a2)

    fig.text(
        0.01,
        0.01,
        "Pilot config: 10,000 consumers, 10 seeds; competition runs use 6 tier rotations and drop "
        "10 burn-in rounds. Error bars and bands: 95% CI, paired within run.",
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
