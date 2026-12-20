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

The app treats each full arm as the population and re-runs the experiment hundreds of
times at smaller sizes. Results below are for men's e-mail vs. control on purchase
conversion, a flat prior, and a loss tolerance of 5% of the control rate.

**Real effect: how often each rule ships the winner**

| Users per arm | p < 0.05 | P(better) > 97.5% | Expected loss < tolerance |
|---|---|---|---|
| 500 | 15% | 15% | 43% |
| 1,000 | 34% | 32% | 66% |
| 2,000 | 60% | 60% | 93% |
| 5,000 | 97% | 97% | 100% |

**No effect (control vs. control): how often each rule ships anyway**

| Users per arm | p < 0.05 | P(better) > 97.5% | Expected loss < tolerance |
|---|---|---|---|
| 500 | 2% | 2% | 9% |
| 1,000 | 2% | 2% | 14% |
| 2,000 | 3% | 2% | 20% |
| 5,000 | 2% | 2% | 24% |

How to read the two tables together:

1. **A posterior probability threshold is not a free upgrade over a p-value.** With a flat
   prior and a matched threshold, the two rules make nearly the same calls.
2. **The expected-loss rule finds real wins with far less data** (93% at 2,000 users vs. 60%).
3. **The cost of that:** when there is no real effect, it ships a do-nothing change 9–24%
   of the time. That is by design. A change that does nothing costs nothing, so the rule is
   relaxed about shipping it. Whether that is acceptable depends on what shipping costs
   (engineering time, e-mail fatigue), and that is a business decision, not a statistical one.

**Peeking (A/A test, 20 looks):** a single look at p < 0.05 is wrong 6% of the time.
Stopping at the first significant look out of 20 is wrong **24%** of the time. A Bayesian
97.5% threshold peeked the same way is wrong 23% of the time. Being Bayesian doesn't make
peeking safe; you still need a planned number of looks or a sequential design.

## What's in the app

| Tab | What it shows |
|---|---|
| Read the test | Posterior for each arm, lift distribution, ship/keep/keep-testing call, side by side with the z-test |
| How small can it be? | Share of simulated experiments each rule ships, from 250 to 20,000 users per arm |
| Peeking | A/A tests on real control users, cumulative false-winner rate as you look more often |
| Revenue per user | Hurdle model: Beta-Binomial for *whether* someone buys × log-normal for *how much*, vs. Welch's t-test |
| Prior sensitivity | The same data under flat, weak, moderate, strong and empirical-Bayes priors |

## Methods

Every model is conjugate, so the posteriors are exact and fast enough to recompute on
every slider move:

- **Binary metrics:** Beta(a, b) prior → Beta(a + x, b + n − x) posterior. Monte Carlo
  draws then give P(B > A), credible intervals, and the **expected loss**
  E[max(p_A − p_B, 0)], the conversion you'd give up on average by shipping B if A is
  actually better.
- **Decision rule:** ship when the expected loss falls below a tolerance you set
  (a share of the control rate).
- **Revenue:** P(buy) ~ Beta-Binomial; log(basket) ~ Normal with a Normal-Inverse-Gamma
  prior; revenue per user = P(buy) · exp(μ + σ²/2).
- **Simulation:** sampling n users without replacement from a 0/1 population makes the
  success count hypergeometric, so the sample-size study draws counts directly.

**Limitations.** Hillstrom baskets are lumpy (many sit near $30), so the log-normal is an
approximation. The test predates modern e-mail tooling, so treat its effect sizes as
illustrative. The simulations treat the observed arms as the population, so they show
sampling noise but not how much the effect drifts over time.

## Run it locally

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt pytest
.venv\Scripts\streamlit run app.py
.venv\Scripts\python -m pytest -q
```

The tests check the Monte Carlo P(B > A) against numerical integration, the z-test
against a chi-square test, posterior recovery on synthetic data, the
peeking-inflation result, and a headless run of the whole app.


## Data

Kevin Hillstrom, *MineThatData E-Mail Analytics and Data Mining Challenge*, March 2008.
The source file spells "Suburban" as "Surburban"; the loader fixes it.
