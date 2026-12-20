"""How small can an A/B test be? Bayesian A/B testing on the Hillstrom e-mail experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats as sps

from explab import data
from explab.sims import peeking_aa, sample_size_study
from explab.stats import (
    BetaPrior,
    NIGPrior,
    compare_binary,
    loss_threshold as accept_threshold,
    newcombe_diff_ci,
    revenue_per_user_draws,
    two_proportion_ztest,
    welch_ttest,
)

st.set_page_config(page_title="How small can an A/B test be?", layout="wide")

# Colors: categorical slots validated with the dataviz palette checker (light surface).
ARM_COLORS = {"control": "#257de0", "treatment": "#f47230"}
RULE_COLORS = {"p": "#00b894", "prob": "#6a4ce2", "loss": "#ec4647"}
RULE_DASH = {"p": "solid", "prob": "dash", "loss": "dot"}
TEXT_2 = "#666666"
GRID = "#ececec"

SIZE_OPTIONS = [250, 500, 1_000, 2_000, 5_000, 10_000, None]


def size_label(n):
    return "All (~21k)" if n is None else f"{n:,}"


def style(fig: go.Figure, x_title: str, y_title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
        font=dict(size=13),
    )
    fig.update_xaxes(title=x_title, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False)
    return fig


def show_chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}%"


@st.cache_data
def load_data() -> pd.DataFrame:
    return data.load()


df = load_data()

# ---------------------------------------------------------------------------
# Sidebar: the experiment and the analyst's choices
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Experiment")
    arm_names = list(data.ARMS)
    control = st.selectbox("Control arm", arm_names, index=0, format_func=data.ARMS.get)
    treatment = st.selectbox(
        "Treatment arm", [a for a in arm_names if a != control], index=0, format_func=data.ARMS.get
    )
    metric = st.radio("Metric", list(data.METRICS), format_func=data.METRICS.get, horizontal=True)
    n_per_arm = st.select_slider(
        "Users per arm", options=SIZE_OPTIONS, value=1_000, format_func=size_label,
        help="Each arm is a random sample of the real users in that arm of the 2008 test.",
    )
    seed = st.number_input("Random seed", value=7, step=1, help="Change it to draw a different sample.")

    st.header("Prior")
    prior_kind = st.radio("Prior on each arm's rate", ["Flat", "Past campaigns"], horizontal=True)
    default_mean = 0.8 if metric == "conversion" else 12.0
    if prior_kind == "Flat":
        prior = BetaPrior(1, 1)
        st.caption("Beta(1, 1): every rate from 0% to 100% equally likely.")
    else:
        prior_mean = st.number_input("Typical rate in past campaigns (%)", 0.05, 99.0, default_mean, 0.1)
        prior_strength = st.select_slider(
            "Prior weight (pseudo-users)", options=[20, 100, 500, 2_000, 10_000], value=100
        )
        prior = BetaPrior.from_mean_strength(prior_mean / 100, prior_strength)
        st.caption(
            f"Beta({prior.a:.2f}, {prior.b:.1f}). Both arms share it, so it pulls them toward the "
            "same rate: a skeptical prior on the lift."
        )

    st.header("Decision rule")
    tolerance = st.slider(
        "Loss you'd accept (% of control rate)", 1, 20, 5,
        help="Ship the treatment once the expected loss of shipping it, if it is actually worse, "
             "is below this share of the control rate.",
    )

rng = np.random.default_rng(int(seed))
sample_a = data.subsample(df, control, n_per_arm, rng)
sample_b = data.subsample(df, treatment, n_per_arm, rng)
x_a, n_a = int(sample_a[metric].sum()), len(sample_a)
x_b, n_b = int(sample_b[metric].sum()), len(sample_b)

summary, draws_a, draws_b = compare_binary(x_a, n_a, x_b, n_b, prior=prior, rng=rng)
# Fixed from the data alone, so changing the prior never moves the bar it is judged against.
loss_threshold = accept_threshold(x_a, n_a, tolerance / 100)
_, p_value = two_proportion_ztest(x_a, n_a, x_b, n_b)
p_value = float(p_value)
ci_lo, ci_hi = newcombe_diff_ci(x_a, n_a, x_b, n_b)

# Full-data answer, treated as the truth in the simulations.
pop_a = data.arm_frame(df, control)[metric].to_numpy()
pop_b = data.arm_frame(df, treatment)[metric].to_numpy()
true_a, true_b = pop_a.mean(), pop_b.mean()

st.title("How small can an A/B test be?")
st.markdown(
    "A Bayesian read of a real marketing experiment: **Kevin Hillstrom's 2008 e-mail test**, "
    "where 64,000 customers were randomly sent a men's e-mail, a women's e-mail, or nothing. "
    "Shrink the sample in the sidebar and compare how a Bayesian decision rule and a p-value "
    "behave when data is scarce."
)

tab_read, tab_size, tab_peek, tab_rev, tab_prior = st.tabs(
    ["Read the test", "How small can it be?", "Peeking", "Revenue per user", "Prior sensitivity"]
)

# ---------------------------------------------------------------------------
# Tab 1: one experiment
# ---------------------------------------------------------------------------

with tab_read:
    metric_name = data.METRICS[metric].lower()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Control", pct(x_a / n_a), help=f"{x_a:,} of {n_a:,} users ({metric_name})")
    c2.metric("Treatment", pct(x_b / n_b), help=f"{x_b:,} of {n_b:,} users ({metric_name})")
    c3.metric("P(treatment better)", pct(summary.prob_b_beats_a, 1))
    c4.metric("Risk if shipped", f"{100 * summary.expected_loss_ship_b:.3f} pp",
              help=f"Expected loss of shipping the treatment. Threshold: {100 * loss_threshold:.3f} pp")
    st.caption(f"{x_a:,} of {n_a:,} control users and {x_b:,} of {n_b:,} treatment users: {metric_name}.")

    ship = summary.expected_loss_ship_b < loss_threshold
    keep = summary.expected_loss_keep_a < loss_threshold
    if ship:
        st.success(
            f"**Ship the treatment.** If it is actually worse, we expect to lose "
            f"{100 * summary.expected_loss_ship_b:.3f} percentage points, under the "
            f"{100 * loss_threshold:.3f} pp we said we'd accept."
        )
    elif keep:
        st.info("**Keep the control.** Not shipping the treatment costs less than the loss we'd accept.")
    else:
        st.warning(
            "**Keep collecting data.** Either choice could still cost more than the loss we'd accept."
        )

    left, right = st.columns(2)
    with left:
        st.subheader("Where each arm's rate probably is")
        lo = min(np.quantile(draws_a, 0.0005), np.quantile(draws_b, 0.0005))
        hi = max(np.quantile(draws_a, 0.9995), np.quantile(draws_b, 0.9995))
        grid = np.linspace(max(lo, 0), hi, 400)
        fig = go.Figure()
        for key, (x, n), label in [
            ("control", (x_a, n_a), "Control"),
            ("treatment", (x_b, n_b), "Treatment"),
        ]:
            a, b = x + prior.a, n - x + prior.b
            fig.add_trace(go.Scatter(
                x=100 * grid, y=sps.beta.pdf(grid, a, b), name=label, mode="lines",
                line=dict(color=ARM_COLORS[key], width=2), fill="tozeroy",
                hovertemplate=f"{label}: %{{x:.2f}}%<extra></extra>",
            ))
        show_chart(style(fig, f"{data.METRICS[metric]} rate (%)", "Posterior density"))
    with right:
        st.subheader("How big the lift probably is")
        lift = (draws_b - draws_a) / draws_a * 100
        clip = np.quantile(lift, [0.005, 0.995])
        lift = lift[(lift >= clip[0]) & (lift <= clip[1])]
        fig = go.Figure(go.Histogram(
            x=lift, nbinsx=80, marker_color=ARM_COLORS["treatment"], opacity=0.85,
            hovertemplate="Lift %{x:.0f}%: %{y} draws<extra></extra>", name="Lift",
        ))
        fig.add_vline(x=0, line_color=TEXT_2, line_width=1, line_dash="dash",
                      annotation_text="no effect", annotation_position="top")
        show_chart(style(fig, "Relative lift of treatment over control (%)", "Posterior draws"))

    st.subheader("Side by side with the classical test")
    st.dataframe(pd.DataFrame({
        "Question": [
            "Is the treatment better?",
            "Range for the difference (pp)",
            "Range for the relative lift",
            "What it tells you to do",
        ],
        "Bayesian (Beta-Binomial)": [
            f"{pct(summary.prob_b_beats_a, 1)} probability it is",
            f"{100 * summary.abs_diff_ci[0]:+.3f} to {100 * summary.abs_diff_ci[1]:+.3f} (95% credible)",
            f"median {100 * summary.rel_lift_median:+.0f}%, 95% range "
            f"{100 * summary.rel_lift_ci[0]:+.0f}% to {100 * summary.rel_lift_ci[1]:+.0f}%",
            "Ship" if ship else ("Keep control" if keep else "Keep testing"),
        ],
        "Frequentist (z-test)": [
            f"p = {p_value:.3f}",
            f"{100 * ci_lo:+.3f} to {100 * ci_hi:+.3f} (95% Newcombe interval)",
            "n/a",
            "Significant at 5%" if p_value < 0.05 else "Not significant: no decision",
        ],
    }), hide_index=True, use_container_width=True)
    st.caption(
        f"With all ~21k users per arm the rates are {pct(true_a)} (control) and {pct(true_b)} "
        "(treatment). The other tabs treat that full-data answer as the truth."
    )

# ---------------------------------------------------------------------------
# Tab 2: sample size study
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Running 1,400 simulated experiments...")
def run_size_study(control, treatment, metric, prior_ab, loss_threshold, reps, seed):
    d = load_data()
    return sample_size_study(
        data.arm_frame(d, control)[metric].to_numpy(),
        data.arm_frame(d, treatment)[metric].to_numpy(),
        sizes=[250, 500, 1_000, 2_000, 5_000, 10_000, 20_000],
        reps=reps,
        prior=BetaPrior(*prior_ab),
        loss_threshold=loss_threshold,
        rng=np.random.default_rng(seed),
    )


with tab_size:
    st.markdown(
        "Re-run the experiment 200 times at each size, each time drawing fresh users from the real "
        "arms. How often does each rule tell you to ship the treatment? The left chart uses the "
        "real treatment; the right one compares control with control, where **every ship is a "
        "mistake**. A rule is only as good as both charts together."
    )
    full_threshold = accept_threshold(int(pop_a.sum()), len(pop_a), tolerance / 100)
    rules = [
        ("freq_ship_b", "p < 0.05 and treatment ahead", "p"),
        ("prob_ship_b", "P(treatment better) > 97.5%", "prob"),
        ("loss_ship_b_rule", f"Expected loss < {tolerance}% of control", "loss"),
    ]
    rule_cols = [c for c, _, _ in rules]

    def ship_chart(rates: pd.DataFrame, y_title: str) -> go.Figure:
        fig = go.Figure()
        for col, label, key in rules:
            fig.add_trace(go.Scatter(
                x=rates["n"], y=100 * rates[col], name=label, mode="lines+markers",
                line=dict(color=RULE_COLORS[key], width=2, dash=RULE_DASH[key]),
                marker=dict(size=8, line=dict(color="white", width=2)),
                hovertemplate=f"{label}: %{{y:.0f}}%<extra></extra>",
            ))
        fig.update_xaxes(type="log", tickvals=rates["n"], ticktext=[f"{n:,}" for n in rates["n"]])
        fig.update_yaxes(range=[0, 102])
        return style(fig, "Users per arm", y_title, 400)

    real = run_size_study(control, treatment, metric, (prior.a, prior.b), full_threshold, 200, int(seed))
    null = run_size_study(control, control, metric, (prior.a, prior.b), full_threshold, 200, int(seed) + 1)
    real_rates = real.groupby("n")[rule_cols].mean().reset_index()
    null_rates = null.groupby("n")[rule_cols].mean().reset_index()

    truth = "better" if true_b > true_a else "worse"
    left, right = st.columns(2)
    with left:
        st.subheader(f"Real treatment ({truth} on all users)")
        show_chart(ship_chart(real_rates, "Experiments that ship the treatment (%)"))
    with right:
        st.subheader("No real effect (control vs control)")
        show_chart(ship_chart(null_rates, "Experiments that ship anyway (%)"))

    _, p_full = two_proportion_ztest(pop_a.sum(), len(pop_a), pop_b.sum(), len(pop_b))
    st.markdown(
        f"**Full-data answer:** the treatment's {data.METRICS[metric].lower()} rate is "
        f"{pct(true_b)} against {pct(true_a)} ({100 * (true_b - true_a):+.2f} pp, "
        f"p = {float(p_full):.1g} on all users). "
        + ("On the left, higher lines find the real win sooner."
           if true_b > true_a else
           "The treatment is worse, so on the left every ship is a mistake too.")
    )
    st.markdown(
        "**How to read it.** With matched error rates, the p-value and the probability threshold "
        "make nearly the same calls. The expected-loss rule ships a real winner with far less "
        "data, and the right chart shows the price: it also ships changes that do nothing, and "
        "more often as the sample grows, because a change that does nothing costs nothing. "
        "Whether that is acceptable depends on what shipping costs you, so the tolerance in the "
        "sidebar is a business decision, not a statistical one."
    )
    with st.expander("Table view"):
        names = {c: l for c, l, _ in rules}
        st.dataframe(pd.concat(
            {"Real treatment": (real_rates.set_index("n") * 100).round(1).rename(columns=names),
             "No real effect": (null_rates.set_index("n") * 100).round(1).rename(columns=names)},
            axis=1,
        ), use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 3: peeking
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Simulating A/A tests with repeated looks...")
def run_peeking(control, metric, prior_ab, looks, reps, seed):
    d = load_data()
    return peeking_aa(
        data.arm_frame(d, control)[metric].to_numpy(),
        looks=looks, reps=reps, prior=BetaPrior(*prior_ab), rng=np.random.default_rng(seed),
    )


with tab_peek:
    st.markdown(
        "An **A/A test**: split the real control users into two groups at random, so there is no "
        "true difference, then check the results as users arrive. Any winner declared is a false "
        "positive."
    )
    looks = st.select_slider("How often you check", options=[5, 10, 20, 50], value=20,
                             format_func=lambda k: f"{k} looks")
    peek = run_peeking(control, metric, (prior.a, prior.b), looks, 300, int(seed))
    look_no = np.arange(1, len(peek["checkpoints"]) + 1)
    fig = go.Figure()
    for key, series, label in [
        ("p", peek["fpr_pvalue_peeking"], "p < 0.05 at any look"),
        ("prob", peek["fpr_prob_peeking"], "P(one arm better) > 97.5% at any look"),
    ]:
        fig.add_trace(go.Scatter(
            x=look_no, y=100 * series, name=label, mode="lines",
            line=dict(color=RULE_COLORS[key], width=2, dash=RULE_DASH[key]),
            hovertemplate=f"{label}: %{{y:.0f}}%<extra></extra>",
        ))
    fig.add_hline(y=5, line_color=TEXT_2, line_width=1, line_dash="dash",
                  annotation_text="5%: the error rate a single look promises",
                  annotation_position="bottom right")
    fig.update_yaxes(rangemode="tozero")
    show_chart(style(fig, "Number of looks so far", "A/A tests that declared a winner (%)", 380))
    st.markdown(
        f"Checking once at the end, the p-value rule is wrong {pct(peek['fpr_pvalue_single_look'], 0)} "
        f"of the time. Checking {looks} times and stopping at the first significant result, it is "
        f"wrong {pct(peek['fpr_pvalue_peeking'][-1], 0)} of the time.\n\n"
        "**Being Bayesian does not fix this on its own.** A fixed '97.5% probability' threshold (the same error rate as p < 0.05 on one look) also "
        "fires more often the more you look. If you need a guaranteed false-positive rate while "
        "checking repeatedly, plan the number of looks in advance or use a sequential design "
        "(alpha spending, always-valid p-values)."
    )
    with st.expander("Table view"):
        st.dataframe(pd.DataFrame({
            "Look": look_no,
            "Users per group": peek["checkpoints"],
            "p < 0.05 by now (%)": (100 * peek["fpr_pvalue_peeking"]).round(1),
            "P > 97.5% by now (%)": (100 * peek["fpr_prob_peeking"]).round(1),
        }), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 4: revenue per user
# ---------------------------------------------------------------------------

with tab_rev:
    st.markdown(
        "Revenue is mostly zeros (about 1 in 100 users buys) with a long tail of basket sizes. A "
        "**hurdle model** splits it in two: a Beta-Binomial for *whether* someone buys and a "
        "log-normal (Normal-Inverse-Gamma prior) for *how much* buyers spend. "
        "Revenue per user = P(buy) × average basket."
    )
    spend_a, spend_b = sample_a["spend"].to_numpy(), sample_b["spend"].to_numpy()
    buy_prior = BetaPrior(1, 1) if prior_kind == "Flat" else BetaPrior.from_mean_strength(0.008, prior.strength)
    rpu_a = revenue_per_user_draws(spend_a, buy_prior, NIGPrior(), 40_000, rng)
    rpu_b = revenue_per_user_draws(spend_b, buy_prior, NIGPrior(), 40_000, rng)
    diff = rpu_b - rpu_a
    p_rev = welch_ttest(spend_a, spend_b)
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Control $/user", f"${rpu_a.mean():.2f}", help=f"Observed mean ${spend_a.mean():.2f}")
    r2.metric("Treatment $/user", f"${rpu_b.mean():.2f}", help=f"Observed mean ${spend_b.mean():.2f}")
    r3.metric("P(earns more)", pct(float(np.mean(diff > 0)), 1))
    r4.metric("Welch t-test", f"p = {p_rev:.3f}")
    lo, hi = np.quantile(diff, [0.005, 0.995])
    fig = go.Figure(go.Histogram(
        x=diff[(diff >= lo) & (diff <= hi)], nbinsx=80, marker_color=ARM_COLORS["treatment"],
        opacity=0.85, name="Difference", hovertemplate="$%{x:.2f}: %{y} draws<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=TEXT_2, line_width=1, line_dash="dash",
                  annotation_text="no difference", annotation_position="top")
    show_chart(style(fig, "Treatment minus control, revenue per user ($)", "Posterior draws"))
    q = np.quantile(diff, [0.025, 0.975])
    st.caption(
        f"95% credible interval for the difference: ${q[0]:+.2f} to ${q[1]:+.2f} per user. "
        "Limitation: Hillstrom baskets are lumpy (many sit near $30), so the log-normal is an "
        "approximation; check it against the observed baskets before trusting the tail."
    )

# ---------------------------------------------------------------------------
# Tab 5: prior sensitivity
# ---------------------------------------------------------------------------

with tab_prior:
    st.markdown(
        "Same data, different priors. If the decision flips between reasonable priors, the data "
        "isn't strong enough yet; if it holds, the prior isn't doing the work."
    )
    pooled = (x_a + x_b) / (n_a + n_b) or 1e-3
    candidates = [
        ("Flat Beta(1, 1)", BetaPrior(1, 1)),
        ("Weak: past rate, 100 users", BetaPrior.from_mean_strength(default_mean / 100, 100)),
        ("Moderate: past rate, 1,000 users", BetaPrior.from_mean_strength(default_mean / 100, 1_000)),
        ("Strong: past rate, 10,000 users", BetaPrior.from_mean_strength(default_mean / 100, 10_000)),
        ("Pooled-data (empirical Bayes), 1,000 users", BetaPrior.from_mean_strength(pooled, 1_000)),
    ]
    rows = []
    for name, pr in candidates:
        s, _, _ = compare_binary(x_a, n_a, x_b, n_b, prior=pr, rng=np.random.default_rng(int(seed)))
        rows.append({
            "Prior": name,
            "P(treatment better)": s.prob_b_beats_a,
            "Lift (posterior median)": s.rel_lift_median,
            "Expected loss if shipped (pp)": 100 * s.expected_loss_ship_b,
            "Decision": "Ship" if s.expected_loss_ship_b < loss_threshold
            else ("Keep control" if s.expected_loss_keep_a < loss_threshold else "Keep testing"),
        })
    table = pd.DataFrame(rows)
    fig = go.Figure(go.Bar(
        y=table["Prior"], x=100 * table["P(treatment better)"], orientation="h",
        marker=dict(color=ARM_COLORS["control"], cornerradius=4),
        text=[f"{100 * v:.1f}%" for v in table["P(treatment better)"]], textposition="outside",
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
    ))
    fig.update_xaxes(range=[0, 118], tickvals=[0, 25, 50, 75, 100])
    fig.update_yaxes(autorange="reversed")
    show_chart(style(fig, "P(treatment better) (%)", "", 300))
    st.dataframe(
        table.style.format({
            "P(treatment better)": "{:.1%}", "Lift (posterior median)": "{:+.1%}",
            "Expected loss if shipped (pp)": "{:.4f}",
        }),
        hide_index=True, use_container_width=True,
    )
    st.caption(
        f"'Past rate' is {default_mean}%, an illustrative benchmark for retail e-mail "
        f"{data.METRICS[metric].lower()}. It was not estimated from independent past campaigns, so "
        "read these rows as a stress test, not as an informed prior; in a real analysis it would "
        "come from earlier campaigns. Every row is judged against the same loss threshold "
        f"({100 * loss_threshold:.3f} pp). Stronger priors shrink both arms toward the same rate, "
        "so they shrink the lift toward zero. The empirical-Bayes row uses this test's own pooled "
        "rate, so it uses the data twice."
    )

st.divider()
st.caption(
    "Data: Kevin Hillstrom, MineThatData E-Mail Analytics and Data Mining Challenge (2008). "
    "All models are conjugate: posteriors are exact, and Monte Carlo draws answer the decision questions."
)
