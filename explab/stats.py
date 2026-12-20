"""Conjugate Bayesian models for A/B tests, plus the frequentist tests they are compared with.

Everything here is closed-form posterior updating (Beta-Binomial, Normal-Inverse-Gamma)
followed by Monte Carlo draws from the posterior to answer decision questions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Binary metrics: Beta-Binomial
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BetaPrior:
    """Beta(a, b) prior on a rate. a + b is the prior's weight in pseudo-users."""

    a: float = 1.0
    b: float = 1.0

    @classmethod
    def from_mean_strength(cls, mean: float, strength: float) -> "BetaPrior":
        if not 0 < mean < 1:
            raise ValueError("prior mean must be in (0, 1)")
        if strength <= 0:
            raise ValueError("prior strength must be positive")
        return cls(a=mean * strength, b=(1 - mean) * strength)

    @property
    def mean(self) -> float:
        return self.a / (self.a + self.b)

    @property
    def strength(self) -> float:
        return self.a + self.b


def beta_posterior(successes, trials, prior: BetaPrior):
    """Posterior Beta parameters after observing `successes` out of `trials`."""
    successes = np.asarray(successes, dtype=float)
    trials = np.asarray(trials, dtype=float)
    return successes + prior.a, trials - successes + prior.b


@dataclass(frozen=True)
class BinaryComparison:
    rate_a_mean: float
    rate_b_mean: float
    rate_a_ci: tuple[float, float]
    rate_b_ci: tuple[float, float]
    prob_b_beats_a: float
    expected_loss_ship_b: float  # E[max(p_a - p_b, 0)]: what shipping B costs if A was better
    expected_loss_keep_a: float  # E[max(p_b - p_a, 0)]: what keeping A costs if B was better
    abs_diff_mean: float
    abs_diff_ci: tuple[float, float]
    rel_lift_mean: float
    rel_lift_median: float  # preferred summary: the lift posterior has a long right tail
    rel_lift_ci: tuple[float, float]


def compare_binary(
    x_a: int,
    n_a: int,
    x_b: int,
    n_b: int,
    prior: BetaPrior = BetaPrior(),
    draws: int = 40_000,
    ci: float = 0.95,
    rng: np.random.Generator | None = None,
) -> tuple[BinaryComparison, np.ndarray, np.ndarray]:
    """Compare two arms on a binary metric. Returns the summary and the posterior draws."""
    rng = rng or np.random.default_rng()
    a_a, b_a = beta_posterior(x_a, n_a, prior)
    a_b, b_b = beta_posterior(x_b, n_b, prior)
    pa = rng.beta(a_a, b_a, size=draws)
    pb = rng.beta(a_b, b_b, size=draws)
    diff = pb - pa
    lift = diff / pa
    lo, hi = (1 - ci) / 2, 1 - (1 - ci) / 2

    def interval(x):
        q = np.quantile(x, [lo, hi])
        return float(q[0]), float(q[1])

    summary = BinaryComparison(
        rate_a_mean=float(a_a / (a_a + b_a)),
        rate_b_mean=float(a_b / (a_b + b_b)),
        rate_a_ci=(float(stats.beta.ppf(lo, a_a, b_a)), float(stats.beta.ppf(hi, a_a, b_a))),
        rate_b_ci=(float(stats.beta.ppf(lo, a_b, b_b)), float(stats.beta.ppf(hi, a_b, b_b))),
        prob_b_beats_a=float(np.mean(diff > 0)),
        expected_loss_ship_b=float(np.mean(np.maximum(-diff, 0))),
        expected_loss_keep_a=float(np.mean(np.maximum(diff, 0))),
        abs_diff_mean=float(np.mean(diff)),
        abs_diff_ci=interval(diff),
        rel_lift_mean=float(np.mean(lift)),
        rel_lift_median=float(np.median(lift)),
        rel_lift_ci=interval(lift),
    )
    return summary, pa, pb


def binary_decision_stats_vec(x_a, n_a, x_b, n_b, prior: BetaPrior, draws: int, rng: np.random.Generator):
    """Vectorised P(B > A) and expected losses for many experiments at once.

    Inputs are equal-shape arrays (one entry per simulated experiment). Returns three
    arrays of that shape: prob_b_beats_a, loss_ship_b, loss_keep_a.
    """
    a_a, b_a = beta_posterior(x_a, n_a, prior)
    a_b, b_b = beta_posterior(x_b, n_b, prior)
    shape = a_a.shape + (draws,)
    pa = rng.beta(a_a[..., None], b_a[..., None], size=shape)
    pb = rng.beta(a_b[..., None], b_b[..., None], size=shape)
    diff = pb - pa
    return (
        (diff > 0).mean(axis=-1),
        np.maximum(-diff, 0).mean(axis=-1),
        np.maximum(diff, 0).mean(axis=-1),
    )


# ---------------------------------------------------------------------------
# Frequentist comparisons
# ---------------------------------------------------------------------------


def two_proportion_ztest(x_a, n_a, x_b, n_b):
    """Two-sided pooled z-test for p_b != p_a. Vectorised; returns (z, p_value)."""
    x_a, n_a, x_b, n_b = (np.asarray(v, dtype=float) for v in (x_a, n_a, x_b, n_b))
    pa, pb = x_a / n_a, x_b / n_b
    pooled = (x_a + x_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (pb - pa) / se, 0.0)
    p = 2 * stats.norm.sf(np.abs(z))
    return z, p


def wilson_ci(x, n, ci: float = 0.95):
    """Wilson score interval for a single proportion."""
    z = stats.norm.ppf(1 - (1 - ci) / 2)
    p = x / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(centre - half), float(centre + half)


def newcombe_diff_ci(x_a, n_a, x_b, n_b, ci: float = 0.95):
    """Newcombe hybrid score interval for p_b - p_a (Newcombe 1998, method 10).

    Unlike the Wald interval it stays sensible with few events, which is exactly the
    small-sample regime this app is about.
    """
    pa, pb = x_a / n_a, x_b / n_b
    la, ua = wilson_ci(x_a, n_a, ci)
    lb, ub = wilson_ci(x_b, n_b, ci)
    d = pb - pa
    return (
        float(d - np.sqrt((pb - lb) ** 2 + (ua - pa) ** 2)),
        float(d + np.sqrt((ub - pb) ** 2 + (pa - la) ** 2)),
    )


def wald_diff_ci(x_a, n_a, x_b, n_b, ci: float = 0.95):
    """Unpooled Wald confidence interval for p_b - p_a."""
    pa, pb = x_a / n_a, x_b / n_b
    se = np.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    zcrit = stats.norm.ppf(1 - (1 - ci) / 2)
    return float(pb - pa - zcrit * se), float(pb - pa + zcrit * se)


def loss_threshold(x_control: int, n_control: int, tolerance: float) -> float:
    """The loss we'd accept, as a share of the control rate.

    Uses the flat-prior estimate (x + 1) / (n + 2) so the threshold depends on the data
    only: changing the prior must not move the goalposts it is judged against.
    """
    return tolerance * (x_control + 1) / (n_control + 2)


# ---------------------------------------------------------------------------
# Revenue per user: hurdle model (Beta-Binomial x log-normal with NIG prior)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NIGPrior:
    """Normal-Inverse-Gamma prior on (mu, sigma^2) of log spend among buyers.

    The defaults are weak: centred on $50 baskets, worth ~1 pseudo-buyer.
    """

    mu0: float = float(np.log(50.0))
    kappa0: float = 1.0
    alpha0: float = 2.0
    beta0: float = 1.0


def nig_posterior(log_values: np.ndarray, prior: NIGPrior):
    n = len(log_values)
    if n == 0:
        return prior.mu0, prior.kappa0, prior.alpha0, prior.beta0
    xbar = float(np.mean(log_values))
    ss = float(np.sum((log_values - xbar) ** 2))
    kappa_n = prior.kappa0 + n
    mu_n = (prior.kappa0 * prior.mu0 + n * xbar) / kappa_n
    alpha_n = prior.alpha0 + n / 2
    beta_n = prior.beta0 + 0.5 * ss + prior.kappa0 * n * (xbar - prior.mu0) ** 2 / (2 * kappa_n)
    return mu_n, kappa_n, alpha_n, beta_n


def lognormal_mean_draws(positive_values, prior: NIGPrior, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Posterior draws of E[spend | spend > 0] under a log-normal model."""
    logs = np.log(np.asarray(positive_values, dtype=float))
    mu_n, kappa_n, alpha_n, beta_n = nig_posterior(logs, prior)
    sigma2 = 1 / rng.gamma(alpha_n, 1 / beta_n, size=draws)  # inverse-gamma draws
    mu = rng.normal(mu_n, np.sqrt(sigma2 / kappa_n))
    return np.exp(mu + sigma2 / 2)


def revenue_per_user_draws(
    spend: np.ndarray,
    beta_prior: BetaPrior,
    nig_prior: NIGPrior,
    draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Posterior draws of revenue per user = P(buy) * E[spend | buy]."""
    spend = np.asarray(spend, dtype=float)
    buyers = spend[spend > 0]
    a, b = beta_posterior(len(buyers), len(spend), beta_prior)
    p = rng.beta(a, b, size=draws)
    return p * lognormal_mean_draws(buyers, nig_prior, draws, rng)


def welch_ttest(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided Welch t-test p-value for mean(b) != mean(a)."""
    if np.var(a) == 0 and np.var(b) == 0:
        return 1.0
    return float(stats.ttest_ind(b, a, equal_var=False).pvalue)
