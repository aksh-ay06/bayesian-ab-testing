"""Repeated-experiment simulations that resample the real Hillstrom users.

Each full arm (about 21k users) fixes the "true" rate for that arm. The sample-size
study draws every simulated experiment fresh from those rates, so the true effect is the
full-data effect and we can count how often each decision rule gets it right.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import BetaPrior, binary_decision_stats_vec, two_proportion_ztest


def sample_size_study(
    pop_a: np.ndarray,
    pop_b: np.ndarray,
    sizes: list[int],
    reps: int,
    prior: BetaPrior,
    loss_threshold: float,
    rng: np.random.Generator,
    draws: int = 3_000,
) -> pd.DataFrame:
    """For each per-arm sample size, run `reps` experiments and record each rule's call.

    pop_a / pop_b are 0/1 outcome arrays for the full arms; their means are the true
    rates. Each experiment's success counts are drawn as Binomial(n, true rate). This is
    sampling new users from the same process, not re-drawing the same 21k people: with
    a finite pool, two large samples from one arm would overlap almost entirely and
    look far more alike than two real experiments would.
    """
    rate_a, rate_b = float(np.mean(pop_a)), float(np.mean(pop_b))
    rows = []
    for n in sizes:
        n_a = n_b = n
        x_a = rng.binomial(n_a, rate_a, size=reps)
        x_b = rng.binomial(n_b, rate_b, size=reps)
        _, p = two_proportion_ztest(x_a, n_a, x_b, n_b)
        prob, loss_ship, loss_keep = binary_decision_stats_vec(
            x_a, np.full(reps, n_a), x_b, np.full(reps, n_b), prior, draws, rng
        )
        for i in range(reps):
            rows.append(
                {
                    "n": n,
                    "rep": i,
                    "p_value": p[i],
                    "observed_diff": x_b[i] / n_b - x_a[i] / n_a,
                    "prob_b_beats_a": prob[i],
                    "loss_ship_b": loss_ship[i],
                    "loss_keep_a": loss_keep[i],
                }
            )
    out = pd.DataFrame(rows)
    out["freq_ship_b"] = (out["p_value"] < 0.05) & (out["observed_diff"] > 0)
    # 97.5% matches the one-sided error of "p < 0.05 and treatment ahead", so the rules compare fairly
    out["prob_ship_b"] = out["prob_b_beats_a"] > 0.975
    out["loss_ship_b_rule"] = out["loss_ship_b"] < loss_threshold
    return out


def peeking_aa(
    pop: np.ndarray,
    looks: int,
    reps: int,
    prior: BetaPrior,
    rng: np.random.Generator,
    draws: int = 2_000,
) -> dict[str, np.ndarray]:
    """A/A test with repeated looks: split one real arm in two at random and peek as users arrive.

    There is no true difference, so every "winner" declared is a false positive.
    Returns per-look arrays and, for each rule, the share of experiments that had
    declared a winner by each look (the cumulative false-positive rate).
    """
    n_total = len(pop)
    half = n_total // 2
    checkpoints = np.unique(np.linspace(half / looks, half, looks).astype(int))
    # Each row is one experiment: users arrive in random order, alternating A, B, A, B...
    orders = np.argsort(rng.random((reps, n_total)), axis=1)[:, : 2 * half]
    outcomes = pop[orders]
    cum_a = np.cumsum(outcomes[:, 0::2], axis=1)
    cum_b = np.cumsum(outcomes[:, 1::2], axis=1)

    p_values = np.empty((reps, len(checkpoints)))
    probs = np.empty_like(p_values)
    for j, n in enumerate(checkpoints):
        x_a, x_b = cum_a[:, n - 1], cum_b[:, n - 1]
        _, p_values[:, j] = two_proportion_ztest(x_a, n, x_b, n)
        probs[:, j], _, _ = binary_decision_stats_vec(
            x_a, np.full(reps, n), x_b, np.full(reps, n), prior, draws, rng
        )

    p_hit = p_values < 0.05
    prob_hit = (probs > 0.975) | (probs < 0.025)  # same two-sided 5% as the p-value rule
    return {
        "checkpoints": checkpoints,
        "p_values": p_values,
        "probs": probs,
        "fpr_pvalue_peeking": np.maximum.accumulate(p_hit, axis=1).mean(axis=0),
        "fpr_prob_peeking": np.maximum.accumulate(prob_hit, axis=1).mean(axis=0),
        "fpr_pvalue_single_look": p_hit[:, -1].mean(),
        "fpr_prob_single_look": prob_hit[:, -1].mean(),
    }
