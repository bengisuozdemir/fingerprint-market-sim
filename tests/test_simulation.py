import numpy as np

from fpmarket import SimConfig, run_monte_carlo, run_single
from fpmarket.consumers import choose
from fpmarket.information import posterior_mean
from fpmarket.metrics import summarize_by_tier


def small_config(**overrides) -> SimConfig:
    cfg = SimConfig(n_consumers=2_000, n_rounds=5, n_seeds=3)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_same_seed_gives_same_result():
    cfg = small_config()
    a = run_single(cfg, seed=1)
    b = run_single(cfg, seed=1)
    assert a.equals(b)


def test_one_row_per_retailer_per_round():
    cfg = small_config()
    df = run_single(cfg, seed=1)
    assert len(df) == 3 * cfg.n_rounds


def test_rotation_covers_all_permutations():
    cfg = small_config()
    df = run_monte_carlo(cfg)
    assert df["assignment"].nunique() == 6


def test_consumer_never_buys_above_wtp_without_noise():
    rng = np.random.default_rng(0)
    wtp = np.array([10.0, 20.0, 30.0])
    prices = np.array([[15.0, 25.0], [15.0, 25.0], [15.0, 25.0]])
    choice = choose(wtp, prices, noise=0.0, rng=rng)
    assert choice.tolist() == [-1, 0, 0]


def test_posterior_mean_shrinks_toward_zero():
    z = np.array([2.0])
    assert posterior_mean(z, 1.0)[0] == 1.0
    assert posterior_mean(z, 0.0)[0] == 2.0


def test_no_data_tier_pays_nothing():
    df = run_single(small_config(), seed=3)
    assert (df.loc[df["tier"] == "none", "data_cost"] == 0).all()


def test_summary_has_all_tiers():
    summary = summarize_by_tier(run_monte_carlo(small_config()))
    assert set(summary["tier"]) == {"none", "noisy", "accurate"}
