import numpy as np

from fpmarket import SimConfig, TierConfig, run_single
from fpmarket.information import draw_signals, posterior
from fpmarket.pricing import best_response_prices
from fpmarket.retailers import Retailer

GRID = np.linspace(30, 100, 141)


def test_best_response_rises_with_expected_wtp():
    mean = np.array([40.0, 50.0, 60.0, 70.0])
    p = best_response_prices(mean, np.full(4, 1.0), np.array([55.0]), 30.0, 2.0, GRID)
    assert np.all(np.diff(p) >= 0)


def test_best_response_undercuts_a_cheaper_rival():
    # A high-value customer: the price should be pulled toward the rival, not set at the WTP.
    p = best_response_prices(np.array([80.0]), np.array([0.5]), np.array([50.0]), 30.0, 2.0, GRID)
    assert p[0] < 60


def test_best_response_never_prices_below_cost():
    p = best_response_prices(np.array([20.0]), np.array([1.0]), np.array([31.0]), 30.0, 2.0, GRID)
    assert p[0] >= 30.0


def test_missed_links_fall_back_to_prior():
    rng = np.random.default_rng(0)
    tier = TierConfig("t", 0.5, p_missed_link=1.0)
    z = draw_signals(rng.standard_normal(1000), tier, rng)
    mean, var = posterior(z, tier.noise_sigma)
    assert np.isnan(z).all() and np.all(mean == 0) and np.all(var == 1)


def test_wrong_links_lower_signal_quality():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(50_000)
    clean = draw_signals(x, TierConfig("c", 0.1), np.random.default_rng(2))
    wrong = draw_signals(x, TierConfig("w", 0.1, p_wrong_link=0.5), np.random.default_rng(2))
    assert np.corrcoef(x, clean)[0, 1] > np.corrcoef(x, wrong)[0, 1] + 0.3


def test_per_profile_fee_is_paid_once():
    cfg = SimConfig(fee_basis="per_profile")
    r = Retailer("B", TierConfig("t", 1.0, data_fee=2.0), np.zeros(10), owned=np.zeros(10, bool))
    idx = np.arange(5)
    assert r.data_cost(idx, cfg) == 10.0
    assert r.data_cost(idx, cfg) == 0.0


def test_markup_heuristic_still_runs():
    cfg = SimConfig(n_consumers=1_000, n_rounds=3, pricing="markup", fee_basis="per_visit")
    assert len(run_single(cfg, seed=0)) == 9


def test_burn_in_drops_early_sales_but_keeps_fees():
    from fpmarket.metrics import per_run_totals

    cfg = SimConfig(n_consumers=1_000, n_rounds=4)
    df = run_single(cfg, seed=0)
    full, late = per_run_totals(df, 0), per_run_totals(df, 2)
    assert (late["sold"] < full["sold"]).all()
    assert (late["data_cost"] == full["data_cost"]).all()


def test_paired_difference_to_none_is_reported():
    from fpmarket import run_monte_carlo
    from fpmarket.metrics import summarize_by_tier

    s = summarize_by_tier(run_monte_carlo(SimConfig(n_consumers=1_000, n_rounds=3, n_seeds=2)))
    assert s.loc[s["tier"] == "none", "gross_profit_vs_none"].iloc[0] == 0
    assert "net_profit_vs_none_ci" in s.columns
