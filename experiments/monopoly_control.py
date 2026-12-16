"""Control experiment: the value of each data tier for a single seller with no rivals.

If the information model works, data must be valuable here, because a monopolist can price
each customer close to their willingness to pay. Comparing this with the three-retailer market
shows how much of the value competition removes.

Usage: python experiments/monopoly_control.py configs/pilot.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from fpmarket import load_config
from fpmarket.consumers import choose, generate_consumers
from fpmarket.information import draw_signals
from fpmarket.retailers import Retailer


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    rows = []
    for s in range(cfg.n_seeds):
        seed = cfg.base_seed + s
        pool = generate_consumers(cfg, np.random.default_rng(seed))
        idx = np.arange(pool.size)
        for k, tier in enumerate(cfg.tiers):
            sig = draw_signals(pool.x, tier, np.random.default_rng([seed, k]))
            r = Retailer("M", tier, sig, owned=np.zeros(pool.size, dtype=bool))
            p = r.quote(idx, cfg, np.array([]))
            bought = choose(
                pool.wtp, p[:, None], cfg.choice_noise, np.random.default_rng([seed, 9])
            )
            bought = bought == 0
            rows.append(
                {
                    "seed": seed,
                    "tier": tier.name,
                    "gross_profit": float(((p - cfg.unit_cost) * bought).sum()),
                    "buy_rate": float(bought.mean()),
                }
            )
    df = pd.DataFrame(rows)
    wide = df.pivot(index="seed", columns="tier", values="gross_profit")
    out = []
    for tier in wide.columns:
        diff = 100 * (wide[tier] / wide["none"] - 1)
        half = stats.sem(diff) * stats.t.ppf(0.975, len(diff) - 1) if tier != "none" else 0.0
        out.append({"tier": tier, "gross_vs_none_pct": diff.mean(), "ci_pct": half})
    res = pd.DataFrame(out)
    path = Path("results") / "monopoly_control"
    path.mkdir(parents=True, exist_ok=True)
    res.to_csv(path / "summary.csv", index=False)
    print(res.round(2).to_string(index=False))
    print(f"Saved to {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/pilot.yaml")
