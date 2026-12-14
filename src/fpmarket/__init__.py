"""Simulation of three retailers competing with different customer data quality."""

from fpmarket.config import SimConfig, TierConfig, load_config
from fpmarket.simulation import run_monte_carlo, run_single

__all__ = ["SimConfig", "TierConfig", "load_config", "run_single", "run_monte_carlo"]
__version__ = "0.1.0"
