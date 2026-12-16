"""Command line entry point: `fpmarket run configs/pilot.yaml`."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from fpmarket.config import load_config
from fpmarket.metrics import summarize_by_tier
from fpmarket.simulation import run_monte_carlo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fpmarket")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run a Monte Carlo experiment from a YAML config")
    run.add_argument("config", type=Path)
    run.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.out / f"{args.config.stem}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = run_monte_carlo(cfg)
    summary = summarize_by_tier(df, burn_in=cfg.burn_in_rounds)

    df.to_csv(out_dir / "rounds.csv", index=False)
    summary.to_csv(out_dir / "summary_by_tier.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    print(summary.round(2).to_string(index=False))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
