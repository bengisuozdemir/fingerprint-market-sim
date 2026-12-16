# The Economic Value of Customer Fingerprints in Online Retail Competition

Seminar project for *Security and Privacy Economics*, TU Munich, WS 2026/27.
Team: Bengisu Özdemir, Arcan Turan Cataloglu.

Three retailers sell the same product to the same pool of synthetic consumers. They differ only in
the customer information they buy:

| Tier | What the retailer sees | Data fee |
|---|---|---|
| `none` | population average only | 0 |
| `noisy` | Z = X + N(0, σ²), linked-session profile | moderate |
| `accurate` | almost X itself (upper benchmark) | high |

Each round, retailers quote a price per visitor (best response to the rivals' previous prices
given their belief about the visitor), and the visitor buys from one of them or leaves (logit
choice with an outside option). Tiers are rotated across
retailers A, B and C, and seeds are paired, so differences come from the information and not from
the firm.

Research question: how do data accuracy and acquisition cost affect prices, retailer profits and
consumer welfare?

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/bengisuozdemir/fingerprint-market-sim.git
cd fingerprint-market-sim
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
```

## Running experiments

```bash
fpmarket run configs/pilot.yaml          # 10k consumers, 10 seeds, ~20 seconds
fpmarket run configs/full.yaml           # 100k consumers, 50 seeds, ~15 minutes
fpmarket run configs/pilot_markup.yaml   # the original markup heuristic, for comparison
python experiments/sweep.py configs/pilot.yaml --tier noisy --field noise_sigma --values 0.5 1 2
python experiments/monopoly_control.py   # control: value of data with no rivals
```

`experiments/sweep.py` varies one tier field (`noise_sigma`, `data_fee`, `p_wrong_link`,
`p_missed_link`) or one top-level field (`privacy_cost`, `choice_noise`, ...). See
`docs/results-2026-12-16.md` for the first results and the exact commands.

Every run writes `rounds.csv`, `summary_by_tier.csv` and the `config.json` it used into a
timestamped folder under `results/`. Results are not committed; rerun from the config instead.

## Layout

```
configs/            YAML experiment configs (one file per experiment)
experiments/        scripts for sweeps and figures
notebooks/          exploration only, move anything reusable into src/
src/fpmarket/
  config.py         SimConfig and tier definitions
  consumers.py      consumer pool, willingness to pay, choice model
  information.py    signals Z = X + eps, linkage errors, posterior of X
  retailers.py      beliefs, quotes, data costs per retailer
  pricing.py        best-response pricing under logit demand
  simulation.py     one market run, Monte Carlo with tier rotation
  metrics.py        per-tier totals, market share, confidence intervals
  cli.py            `fpmarket run <config>`
tests/              pytest tests, run by GitHub Actions on every push
docs/               notes, literature, paper draft material
```

## Working together

- `main` should always pass the tests. Work on a branch (`feature/linkage-errors`,
  `fix/choice-model`) and open a pull request; the other person reviews it.
- Change behaviour through configs where you can, so old results stay reproducible.
- Keep the random seed in every experiment. Use `rng` passed down from `run_single`,
  never `np.random.*` global functions.

## Open modelling questions

- Add a horizontal (brand) preference that browsing history can reveal; see the results note.
- Cyber insurance variant with Poisson claims as an alternative application.
