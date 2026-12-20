# How small can an A/B test be?

An interactive Bayesian A/B testing app built on a real marketing experiment: the
**Hillstrom MineThatData e-mail test (2008)**, where 64,000 customers were randomly sent
a men's merchandise e-mail, a women's merchandise e-mail, or nothing.

The question it answers: **when you can't afford 20,000 users per arm, what should you
decide, and how often will you be wrong?** You shrink the sample, and the app shows how
a Bayesian decision rule and a classical p-value behave on the same data.

**Live app:** https://bayesian-ab-testing-grhmd7jwctggvwd5eayle9.streamlit.app/

## The decision, on the full data

| | No e-mail | Men's e-mail |
|---|---|---|
| Purchase conversion | 0.57% | 1.25% |
| Users | 21,306 | 21,307 |

- P(men's e-mail converts better) > 99.99%
- Relative lift: **+119%** (95% credible interval +77% to +171%)
- Expected loss of shipping it: effectively zero

**Ship the men's e-mail.** That part is easy. The interesting question is how much
smaller the test could have been.

## What the simulations show

The app takes each full arm's rate as the truth and re-runs the experiment 400 times at
each smaller size, drawing new users from those rates. Results below are for men's e-mail vs. control on purchase
conversion, a flat prior, and a loss tolerance of 5% of the control rate.

**Real effect: how often each rule ships the winner**

| Users per arm | p < 0.05 | P(better) > 97.5% | Expected loss < tolerance |
|---|---|---|---|
| 500 | 16% | 15% | 42% |
| 1,000 | 37% | 34% | 66% |
| 2,000 | 62% | 62% | 91% |
| 5,000 | 94% | 94% | 100% |

**No effect (control vs. control): how often each rule ships anyway**

| Users per arm | p < 0.05 | P(better) > 97.5% | Expected loss < tolerance |
|---|---|---|---|
| 500 | 1% | 0% | 8% |
| 1,000 | 2% | 2% | 14% |
| 2,000 | 1% | 1% | 23% |
| 5,000 | 3% | 4% | 34% |
| 20,000 | 2% | 2% | 46% |

How to read the two tables together:

1. **A posterior probability threshold is not a free upgrade over a p-value.** With a flat
   prior and a matched threshold, the two rules make nearly the same calls.
2. **The expected-loss rule finds real wins with far less data** (91% at 2,000 users vs. 62%).
3. **The cost of that:** when there is no real effect, it ships a do-nothing change 8–46%
   of the time, and more often as the sample grows. That is by design: once both rates are
   pinned down, shipping either arm costs almost nothing, so the rule approaches a coin flip. A change that does nothing costs nothing, so the rule is
   relaxed about shipping it. Whether that is acceptable depends on what shipping costs
   (engineering time, e-mail fatigue), and that is a business decision, not a statistical one.

**Peeking (A/A test, 20 looks):** a single look at p < 0.05 is wrong 6% of the time.
Stopping at the first significant look out of 20 is wrong **24%** of the time. A Bayesian
97.5% threshold peeked the same way is wrong 23% of the time. Being Bayesian doesn't make
peeking safe; you still need a planned number of looks or a sequential design.

## What's in the app

| Tab | What it shows |
|---|---|
| Read the test | Posterior for each arm, lift distribution (median and 95% range), ship/keep/keep-testing call, side by side with the z-test and a Newcombe interval |
| How small can it be? | Share of simulated experiments each rule ships, from 250 to 20,000 users per arm, for the real treatment and for a no-effect control-vs-control test side by side |
| Peeking | A/A tests on real control users, cumulative false-winner rate as you look more often |
| Revenue per user | Hurdle model: Beta-Binomial for *whether* someone buys × log-normal for *how much*, vs. Welch's t-test |
| Prior sensitivity | The same data under flat, weak, moderate, strong and empirical-Bayes priors, all judged against one fixed loss threshold |

## Methods

Every model is conjugate, so the posteriors are exact and fast enough to recompute on
every slider move:

- **Binary metrics:** Beta(a, b) prior → Beta(a + x, b + n − x) posterior. Monte Carlo
  draws then give P(B > A), credible intervals, and the **expected loss**
  E[max(p_A − p_B, 0)], the conversion you'd give up on average by shipping B if A is
  actually better.
- **Decision rule:** ship when the expected loss falls below a tolerance you set, as a
  share of the control rate. The control rate behind it is the flat-prior estimate
  (x + 1)/(n + 2), so switching priors never moves the threshold.
- **Classical comparison:** pooled two-proportion z-test, with a Newcombe hybrid score
  interval for the difference. The Wald interval misbehaves at the handful of conversions
  a small test sees.
- **Lift:** reported as the posterior median. The relative-lift posterior has a long right
  tail; at 1,000 users per arm its mean is +181% while its median is +142%.
- **Revenue:** P(buy) ~ Beta-Binomial; log(basket) ~ Normal with a Normal-Inverse-Gamma
  prior; revenue per user = P(buy) · exp(μ + σ²/2).
- **Simulation:** each experiment's conversions are drawn as Binomial(n, full-arm rate),
  i.e. new users from the same process. Re-drawing from the same 21k people would make
  two large samples overlap and look more alike than real experiments.

**Checks on real data.** Across 400 resampled experiments, 95% credible intervals for the
conversion difference contained the full-data value 97%, 95% and 98% of the time at 250,
1,000 and 5,000 users per arm. On all users, the hurdle model's revenue per user lands
within 2% of the observed mean in every arm ($1.40 vs. $1.42 for the men's e-mail).

**Limitations.** Hillstrom baskets are lumpy (many sit near $30), so the log-normal fits the
average basket well but not the shape of the tail. The "past campaign" prior is an
illustrative benchmark, not one estimated from independent campaigns. The test predates modern e-mail tooling, so treat its effect sizes as
illustrative. The simulations take the full-data rates as the truth, so they show sampling
noise but not how much the effect drifts over time.

## Run it locally

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt pytest
.venv\Scripts\streamlit run app.py
.venv\Scripts\python -m pytest -q
```

The tests check the Monte Carlo P(B > A) against numerical integration, the z-test
against a chi-square test, the Newcombe interval against Newcombe's (1998) published
example, posterior recovery on synthetic data, the peeking-inflation result, and a
headless run of the whole app. GitHub Actions runs them on every push.


## Data

Kevin Hillstrom, *MineThatData E-Mail Analytics and Data Mining Challenge*, March 2008.
The source file spells "Suburban" as "Surburban"; the loader fixes it.
