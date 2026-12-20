import numpy as np
import pytest
from scipy import integrate, stats as sps

from explab.sims import peeking_aa, sample_size_study
from explab.stats import (
    BetaPrior,
    NIGPrior,
    beta_posterior,
    compare_binary,
    lognormal_mean_draws,
    loss_threshold,
    newcombe_diff_ci,
    revenue_per_user_draws,
    two_proportion_ztest,
    wald_diff_ci,
)


def exact_prob_b_beats_a(a_a, b_a, a_b, b_b):
    """P(p_b > p_a) by numerical integration, to check the Monte Carlo estimate."""
    f = lambda x: sps.beta.pdf(x, a_a, b_a) * sps.beta.sf(x, a_b, b_b)
    return integrate.quad(f, 0, 1, limit=200)[0]


def test_beta_posterior_is_conjugate_update():
    a, b = beta_posterior(7, 100, BetaPrior(2, 3))
    assert (a, b) == (9, 96)


def test_prior_from_mean_strength():
    prior = BetaPrior.from_mean_strength(0.01, 200)
    assert prior.mean == pytest.approx(0.01)
    assert prior.strength == pytest.approx(200)
    with pytest.raises(ValueError):
        BetaPrior.from_mean_strength(1.5, 10)


def test_prob_b_beats_a_matches_numerical_integral():
    rng = np.random.default_rng(0)
    summary, _, _ = compare_binary(12, 1000, 20, 1000, draws=200_000, rng=rng)
    exact = exact_prob_b_beats_a(13, 989, 21, 981)
    assert summary.prob_b_beats_a == pytest.approx(exact, abs=0.005)


def test_identical_arms_are_a_coin_flip_with_equal_losses():
    summary, _, _ = compare_binary(50, 5000, 50, 5000, draws=200_000, rng=np.random.default_rng(1))
    assert summary.prob_b_beats_a == pytest.approx(0.5, abs=0.01)
    assert summary.expected_loss_ship_b == pytest.approx(summary.expected_loss_keep_a, rel=0.05)


def test_clear_winner_has_tiny_loss():
    summary, _, _ = compare_binary(100, 10_000, 300, 10_000, rng=np.random.default_rng(2))
    assert summary.prob_b_beats_a > 0.999
    assert summary.expected_loss_ship_b < 1e-6
    assert summary.rel_lift_ci[0] > 1.0  # lift is roughly +200%


def test_ztest_matches_chi_square_without_correction():
    table = np.array([[30, 970], [45, 955]])
    _, p = two_proportion_ztest(30, 1000, 45, 1000)
    chi2_p = sps.chi2_contingency(table, correction=False)[1]
    assert float(p) == pytest.approx(chi2_p, rel=1e-9)


def test_ztest_with_no_events_returns_p_one():
    _, p = two_proportion_ztest(0, 100, 0, 100)
    assert float(p) == 1.0


def test_wald_interval_contains_observed_difference():
    lo, hi = wald_diff_ci(30, 1000, 45, 1000)
    assert lo < 0.015 < hi


def test_lognormal_mean_recovers_true_mean_with_lots_of_data():
    rng = np.random.default_rng(3)
    mu, sigma = np.log(80), 0.7
    data = rng.lognormal(mu, sigma, size=20_000)
    draws = lognormal_mean_draws(data, NIGPrior(), 20_000, rng)
    assert np.mean(draws) == pytest.approx(np.exp(mu + sigma**2 / 2), rel=0.02)


def test_revenue_per_user_matches_empirical_mean():
    rng = np.random.default_rng(4)
    n = 50_000
    buy = rng.random(n) < 0.02
    spend = np.where(buy, rng.lognormal(np.log(90), 0.6, size=n), 0.0)
    draws = revenue_per_user_draws(spend, BetaPrior(), NIGPrior(), 20_000, rng)
    assert np.mean(draws) == pytest.approx(spend.mean(), rel=0.08)


def test_sample_size_study_null_has_low_false_ship_rate():
    rng = np.random.default_rng(5)
    pop = (rng.random(20_000) < 0.01).astype(int)
    out = sample_size_study(pop, pop.copy(), [2000], reps=400, prior=BetaPrior(),
                            loss_threshold=1e-4, rng=rng, draws=1000)
    # One-sided share of a 5% two-sided test is about 2.5%
    assert out["freq_ship_b"].mean() < 0.06


def test_peeking_inflates_false_positives():
    rng = np.random.default_rng(6)
    pop = (rng.random(8_000) < 0.05).astype(int)
    res = peeking_aa(pop, looks=20, reps=300, prior=BetaPrior(), rng=rng, draws=500)
    fpr = res["fpr_pvalue_peeking"]
    assert np.all(np.diff(fpr) >= 0)  # cumulative: can only go up
    assert res["fpr_pvalue_single_look"] < 0.10
    assert fpr[-1] > res["fpr_pvalue_single_look"]


def test_newcombe_matches_published_example():
    # Newcombe (1998), Table II example: 56/70 vs 48/80, method 10 gives 0.0524 to 0.3339
    lo, hi = newcombe_diff_ci(48, 80, 56, 70)
    assert lo == pytest.approx(0.0524, abs=5e-4)
    assert hi == pytest.approx(0.3339, abs=5e-4)


def test_newcombe_stays_inside_bounds_with_zero_events():
    lo, hi = newcombe_diff_ci(0, 200, 3, 200)
    assert -1 <= lo < 0 < hi <= 1


def test_lift_median_is_below_mean_for_skewed_posterior():
    summary, _, _ = compare_binary(5, 1000, 13, 1000, rng=np.random.default_rng(7))
    assert summary.rel_lift_median < summary.rel_lift_mean


def test_loss_threshold_does_not_depend_on_prior():
    # Same data, so the same threshold: the function never sees the prior
    assert loss_threshold(5, 1000, 0.05) == pytest.approx(0.05 * 6 / 1002)
