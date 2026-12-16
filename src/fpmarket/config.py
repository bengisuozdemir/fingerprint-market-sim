"""Experiment configuration. Every run is fully described by one SimConfig."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class TierConfig:
    """One information tier that a retailer can be assigned to."""

    name: str
    # Std. dev. of the signal noise. None means the retailer sees no individual data.
    noise_sigma: float | None
    # Fee paid per customer profile (see SimConfig.fee_basis for when it is charged).
    data_fee: float = 0.0
    # Fingerprint linkage errors. A wrong link attaches another consumer's profile;
    # a missed link leaves the retailer with no individual signal for that consumer.
    p_wrong_link: float = 0.0
    p_missed_link: float = 0.0


@dataclass
class SimConfig:
    # Market size
    n_consumers: int = 10_000
    n_rounds: int = 20
    # Rounds dropped from sales and profit summaries (start-up phase). Data fees still count.
    burn_in_rounds: int = 10
    visitors_per_round: float = 0.25  # share of the pool that shows up each round

    # Willingness to pay: wtp_i = wtp_mean + wtp_scale * X_i, X_i ~ N(0, 1)
    wtp_mean: float = 50.0
    wtp_scale: float = 12.0
    # Logit taste noise in the consumer's choice (larger = more random choices)
    choice_noise: float = 2.0

    # Seller side
    unit_cost: float = 30.0
    # "best_response": each round, maximise expected profit per visitor given the posterior
    #   on WTP and the rivals' average prices from the previous round.
    # "markup": the original heuristic (estimated WTP + adaptive markup), kept for comparison.
    pricing: str = "best_response"
    price_grid_size: int = (
        31  # coarse price grid from unit_cost to wtp_mean + 4 * wtp_scale, then refined
    )

    # Only used by pricing="markup"
    initial_markup: float = 0.0  # starting offset added to the estimated WTP
    markup_step: float = 0.5  # how much a seller adjusts its markup after each round
    target_conversion: float = 0.5

    # "per_profile": the data fee is paid once per consumer profile bought (a broker sells
    #   the profile, the retailer keeps it). "per_visit": paid on every lookup.
    fee_basis: str = "per_profile"
    # Privacy cost per profile *use* (every visit priced with data), paid by the seller
    privacy_cost: float = 0.0

    # Information tiers. Retailers A, B, C are rotated across these.
    tiers: list[TierConfig] = field(
        default_factory=lambda: [
            TierConfig("none", None, 0.0),
            TierConfig("noisy", 1.0, 0.5),
            TierConfig("accurate", 0.1, 1.5),
        ]
    )

    # Monte Carlo
    n_seeds: int = 30
    base_seed: int = 2026
    rotate_tiers: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path) -> SimConfig:
    """Read a YAML file into a SimConfig. Unknown keys raise a TypeError."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    tiers = raw.pop("tiers", None)
    cfg = SimConfig(**raw)
    if tiers is not None:
        cfg.tiers = [TierConfig(**t) for t in tiers]
    return cfg
