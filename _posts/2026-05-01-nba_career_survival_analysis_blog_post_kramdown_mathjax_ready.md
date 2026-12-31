---
layout: post
title: "Draft Pedigree vs. On-Court Buckets: Modeling NBA Career Longevity with Survival Analysis"
image: "/posts/nba-survival-title-img.png"
tags: [Survival Analysis, Reliability Theory, Sports Analytics, NBA, R]
---

<script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>

In this project we apply parametric Accelerated Failure Time (AFT) models and semiparametric Cox Proportional Hazards (Cox-PH) regression to three decades of NBA Draft data—quantifying how draft capital and scoring output govern a player's career lifespan while accounting for active, right-censored players.

# Table of contents

- [00. Project Overview](#overview-main)
    - [Context](#overview-context)
    - [Actions](#overview-actions)
    - [Results](#overview-results)
    - [Growth/Next Steps](#overview-growth)
- [01. Data Overview & Reliability Foundations](#data-overview)
    - [Defining Failure Time, Calendar Time & Right Censoring](#reliability-foundations)
    - [From Raw Draft Records to Survival-Ready Data](#data-pipeline)
- [02. Parametric Regression: Accelerated Failure Time (AFT) Models](#aft-models)
    - [Concept Overview](#aft-concept)
    - [Setting the Baseline & Fitting Weibull vs. Lognormal Models](#aft-fitting)
    - [Model Selection via Akaike Information Criterion (AIC)](#aft-selection)
    - [Model Diagnostics via Deviance Residual Q-Q Plots](#aft-diagnostics)
    - [Interpreting AFT Multipliers & Acceleration Factors](#aft-interpretation)
- [03. Semiparametric Regression: Cox Proportional Hazards Model](#cox-ph-model)
    - [Concept Overview & Partial Likelihood](#cox-concept)
    - [Model Fitting & Hazard Ratio Estimation](#cox-fitting)
    - [Testing the Proportional Hazards Assumption (Schoenfeld Residuals)](#cox-diagnostics)
    - [Interpreting Cox Hazard Ratios](#cox-interpretation)
- [04. Visualizing Player Profiles: Survival & Hazard Curves](#profile-curves)
    - [Comparing Archetypes: Lottery Scorer vs. 2nd-Round Role Player](#profile-grid)
    - [Interpreting the Estimated Survival & Cumulative Hazard Plots](#profile-interpretation)
- [05. Executive Findings & Front-Office Application](#application-findings)
- [06. Growth & Next Steps](#growth-next-steps)

---

<a name="overview-main"></a>
# Project Overview

<a name="overview-context"></a>
### Context

Every June, NBA front offices invest millions of dollars in guaranteed rookie-scale contracts and roster spots across 60 draft selections. Yet NBA careers are notoriously fragile: while franchise cornerstones stay in the league for 15 to 22 seasons, hundreds of draftees wash out before their second contract.

Traditional regression methods like Ordinary Least Squares (OLS) fail when modeling career duration for two fundamental reasons covered in **STAT 8720 (Reliability Theory & Survival Analysis)**:

1. **Non-Negative, Skewed Lifetimes:** Time-to-event data ($$T > 0$$) violates normal residual assumptions and exhibits time-varying exit rates (a player's risk of leaving the NBA in Year 2 looks nothing like their risk in Year 10).
2. **Incomplete Follow-Up (Right Censoring):** Hundreds of players drafted between 1990 and 2021 were still active when our observation window closed in 2022. Dropping active players biases career lengths downward toward fast washouts, while treating their current season count as their final career length underestimates longevity—especially for recent draft classes.

To rigorously evaluate **Problem 5 (*Own Data Set – Reliability Analysis*)**, we turn to **Failure Time Regression Models with Covariates** to answer four core questions:

* **Part (a):** How do competing parametric **Accelerated Failure Time (AFT)** distributions (Weibull vs. Lognormal) fit NBA career durations, what do their residual diagnostics and AIC scores reveal, and how do draft tier and scoring output scale expected career length?
* **Part (b):** What does a semiparametric **Cox Proportional Hazards (Cox-PH)** model reveal about the instantaneous risk of exiting the league, and do our covariates satisfy the proportional hazards assumption over time?
* **Part (c):** How do the estimated **Survival Functions** $$S(t)$$ and **Hazard / Cumulative Hazard Functions** $$H(t)$$ diverge across concrete player archetypes (such as a 15 PPG Lottery pick versus a 5 PPG 2nd-Round pick)?
* **Part (d):** What actionable conclusions emerge when synthesizing both modeling frameworks into a cohesive analytical report?

<br>
<br>

<a name="overview-actions"></a>
### Actions

We began with a historical database of 1,868 NBA Draft selections spanning 1990–2021 (`draft-data-20-years.csv`) and engineered an analysis-ready survival dataset of $$n = 1,621$$ NBA players who logged at least one official season (`nba_survival_ready.csv`). Each player is represented as a censored survival pair $$(T_i, \delta_i)$$, where $$T_i$$ (`Seasons_Played`) measures total NBA seasons and $$\delta_i$$ (`Status`) indicates whether the player's NBA career concluded ($$\delta_i = 1$$) or remained active/right-censored at the 2022 study cutoff ($$\delta_i = 0$$).

To address **Part (a)**, we set `2nd Round` (picks 31–60) as our categorical reference baseline so coefficients directly measure the longevity advantage of `Late 1st Round` (picks 15–30) and `Lottery` (picks 1–14) selections alongside continuous scoring production (`Career_PPG`). Using `survival::survreg()`, we estimated both a **Weibull AFT** model (Gumbel error terms) and a **Lognormal AFT** model (Normal error terms) via Maximum Likelihood Estimation (MLE), compared goodness-of-fit using **Akaike's Information Criterion (AIC)**, and evaluated distributional adequacy via **Deviance Residual Q-Q Plots**.

To address **Part (b)**, we fitted a semiparametric **Cox Proportional Hazards** model via `survival::coxph()`, which estimates covariate Hazard Ratios without restricting the baseline hazard $$h_0(t)$$ to a fixed parametric curve. We then audited the foundational proportional hazards assumption both formally and visually using **scaled Schoenfeld residuals** (`cox.zph()`).

Finally, to address **Part (c)** and **Part (d)**, we constructed a prediction grid contrasting two realistic NBA archetypes—a **Lottery Pick averaging 15 PPG** and a **2nd-Round Pick averaging 5 PPG**—and used `survfit()`, `survminer::ggsurvplot()`, and `gridExtra::grid.arrange()` to project side-by-side survival probability curves $$S(t)$$ and cumulative hazard trajectories $$H(t)$$.

<br>
<br>

<a name="overview-results"></a>
### Results

Across all 1,621 players (1,263 observed career exits and 358 right-censored active players), every modeled covariate—`Late 1st Round`, `Lottery`, and `Career_PPG`—proved highly statistically significant ($$p < 0.0001$$) across both AFT and Cox-PH frameworks:

* **Lognormal AFT Outperforms Weibull AFT:** Model selection strongly favored the **Lognormal AFT** specification ($$\text{AIC} = 6617.59$$) over the **Weibull AFT** specification ($$\text{AIC} = 6694.15$$, $$\Delta\text{AIC} = 76.56$$). Visually, Lognormal deviance residuals tracked their theoretical quantile line much more tightly, reflecting the non-monotonic, "upside-down bathtub" (UBT) hazard of NBA careers—where exit risk spikes sharply as rookie contracts expire before tapering off for established veterans.
* **On-Court Scoring (`Career_PPG`) Is the Ultimate Lifespan Multiplier:** In the winning Lognormal AFT model, each additional point per game ($$\hat{\beta} = 0.12160$$) multiplies expected career duration by $$e^{0.12160} = 1.1293$$ (**+12.93% longer career** per 1 PPG, holding draft tier constant). In the Cox-PH model, each additional PPG yields a Hazard Ratio of $$e^{-0.23201} = 0.7929$$, reducing the instantaneous risk of career termination by **20.71%**.
* **Draft Pedigree Buys Crucial Runway—Even at Equal Scoring Output:** Holding `Career_PPG` constant, being selected in the **Lottery** ($$\hat{\beta} = 0.32768$$) multiplies expected career duration by $$e^{0.32768} = 1.3878$$ (**+38.78% longer** than a 2nd-Round pick) and lowers instantaneous exit hazard to $$\text{HR} = 0.6569$$ (**34.31% lower exit risk**). Interestingly, `Late 1st Round` picks ($$\hat{\beta} = 0.35901$$, time multiplier $$e^{0.35901} = 1.4319$$, $$\text{HR} = 0.6999$$) enjoy a comparable—and in AFT terms slightly higher—conditional boost once `Career_PPG` is held constant, showing that guaranteed first-round contracts protect early career survival while much of the raw Lottery advantage flows through higher scoring roles.
* **Important Diagnostic Nuance (Time-Varying Hazards):** Schoenfeld residual tests (`cox.zph`) rejected strict proportional hazards ($$p < 0.0001$$ globally), revealing that draft-pedigree protection is strongest early in a career (during rookie deals) and fades over time. This makes our Lognormal AFT model especially valuable, as AFT models do not rely on proportional hazards!

<br>
<br>

<a name="overview-growth"></a>
### Growth/Next Steps

* **Address Non-Proportional Hazards in Cox Regression:** Because `cox.zph()` flagged time-varying covariate effects, extending the Cox model with time-interaction terms (`tt()`), piecewise time-split coefficients (e.g., Years 1–4 rookie contract window vs. Years 5+ veteran window), or stratification (`strata(Draft_Tier)`) would directly account for rookie-scale contract structure.
* **Align Weibull Q-Q Plots with Exact Gumbel Quantiles:** While `qqnorm()` provides a quick check on deviance residuals, Weibull AFT errors theoretically follow a Gumbel (Extreme Value) distribution—so plotting sorted residuals against $$\log(-\log(1 - p))$$ theoretical quantiles (and testing a Log-logistic AFT model) would make parametric diagnostics even sharper.
* **Two-Part Hurdle / Left-Truncation Modeling:** Filtering out the 247 draftees who played 0 NBA seasons conditions our inference on players who debuted ($$T \ge 1$$). Pairing a logistic hurdle model for *probability of NBA debut* with our survival model—and using exact season-by-season active rosters to avoid misclassifying injured players who sat out 2021–22—would make this pipeline production-ready for an NBA front office.

<br>
<br>

---

<a name="data-overview"></a>
# Data Overview & Reliability Foundations

<a name="reliability-foundations"></a>
### Defining Failure Time, Calendar Time & Right Censoring

Before writing a single line of modeling code, reliability theory requires us to precisely define three elements of our failure-time process:

1. **Time Origin & Scale of Measurement:** Rather than chronological dates, our scale of measurement is **NBA Seasons Played** ($$T > 0$$), starting from a player's NBA debut. Even though prospects enter the league in different **Calendar Years** (1990 through 2021), survival analysis aligns every player onto a common survival-time axis starting at $$t = 0$$ (converting staggered calendar-time entry into duration from debut).
2. **The "Failure" Event:** In engineering, an event is component breakdown; in biomedicine, mortality or relapse. Here, the event of interest ($$\delta_i = 1$$) is **permanent exit / retirement from the NBA**.
3. **Right Censoring ($$\delta_i = 0$$):** Because players enter the league in staggered draft classes and our study closes after the 2021–22 season, active players have only partially observed career lengths. We know their true lifetime satisfies $$T_i > t_i$$, making them **Type-I / staggered-entry right-censored** observations.

In our survival framework, every player $$i \in \{1, \dots, n\}$$ contributes to the likelihood function according to their censoring indicator $$\delta_i$$:

$$L(\theta \mid T) = \prod_{i=1}^{n} \left[ f(t_i; \theta) \right]^{\delta_i} \left[ S(t_i; \theta) \right]^{1 - \delta_i}$$

* **Exited players ($$\delta_i = 1$$)** contribute their exact probability density $$f(t_i; \theta)$$—the likelihood of exiting at season $$t_i$$.
* **Active/censored players ($$\delta_i = 0$$)** contribute their survival probability $$S(t_i; \theta) = P(T > t_i)$$—ensuring we extract full statistical value from active stars and recent draftees without discarding them!

Note that this likelihood relies on **independent (non-informative) censoring** ($$T \perp C$$): the fact that a player is censored in 2022 (because they were drafted recently, say in 2019) is unrelated to their underlying career-ending risk at that tenure compared to earlier cohorts.

<br>

<a name="data-pipeline"></a>
### From Raw Draft Records to Survival-Ready Data

Our raw dataset (`draft-data-20-years.csv`) contains 1,868 drafted players across 26 columns, including draft year (`DraftYr`), overall pick (`Pk`), total seasons (`Yrs`), per-game averages (`MPG`, `PPG`, `RPG`, `APG`), and advanced value metrics (`WS`, `BPM`, `VORP`).

To construct `nba_survival_ready.csv`, the raw draft records were transformed through four domain-specific preprocessing rules:

* **Filtering to NBA Debutants (Left-Truncation Nuance):** 247 drafted players (predominantly 2nd-round "draft-and-stash" international prospects or training-camp cuts) had missing `Yrs` values because they never logged an NBA season. Removing those 247 observations leaves $$n = 1,621$$ **players** who officially debuted ($$T \ge 1$$). In reliability terms, our analysis models longevity *conditional on surviving to NBA debut*.
* **Engineering the Right-Censoring Flag (`Status`):** If `DraftYr + Seasons_Played == 2022`, the player was active at the end of the observation window and coded as right-censored (`Status = 0`, **358 players or 22.09%**). Otherwise, their NBA tenure concluded prior to 2022 and was coded as an observed exit (`Status = 1`, **1,263 players or 77.91%**).
* **Grouping Picks into Contract-Aligned Draft Tiers (`Draft_Tier`):**
    * **Lottery** (Picks 1–14, $$n = 447$$): High-investment selections with guaranteed first-round rookie-scale contracts and organizational priority.
    * **Late 1st Round** (Picks 15–30, $$n = 499$$): Guaranteed first-round rookie-scale contracts, typically drafted onto playoff rosters.
    * **2nd Round** (Picks 31–60, $$n = 675$$): Non-guaranteed or shorter contracts with far less front-office sunk cost.
* **Selecting Core Performance & Pedigree Features:** Across the 1,621 players, `Seasons_Played` averages **6.31 seasons** ($$\text{SD} = 4.64$$, median $$= 5.0$$, range 1–22), while `Career_PPG` averages **7.22 points per game** ($$\text{SD} = 4.97$$, median $$= 6.10$$, range 0.0–27.1).

After preprocessing, `nba_survival_ready.csv` has a clean, player-level structure ready for survival regression:

<br>

| **Player** | **Seasons_Played** | **Status** | **Draft_Tier** | **Draft_Pick** | **Career_PPG** | **Career_MPG** | **Career_Win_Shares** |
|---|---|---|---|---|---|---|---|
| Derrick Coleman | 15 | 1 | Lottery | 1 | 16.5 | 33.2 | 64.3 |
| Gary Payton | 17 | 1 | Lottery | 2 | 16.3 | 35.3 | 145.5 |
| Toni Kukoc | 13 | 1 | 2nd Round | 29* | 11.6 | 26.3 | 59.6 |
| Jayson Tatum | 5 | 0 | Lottery | 3 | 20.9 | 33.4 | 35.2 |
| Nikola Jokic | 7 | 0 | 2nd Round | 41 | 19.7 | 30.4 | 80.4 |
| Ayo Dosunmu | 1 | 0 | 2nd Round | 38 | 8.8 | 27.4 | 3.2 |

*(Note: In 1990 when the NBA had 27 teams, Pick 29 fell in the 2nd Round—a detail preserved in the historical tier mapping.)*

---

<a name="aft-models"></a>
# Parametric Regression: Accelerated Failure Time (AFT) Models

*(Solves **Part a** of `NBA Survival Analysis Question.pdf`: Apply at least two AFT models, perform parameter estimation, model diagnostics, and model selection, and interpret parameters and covariate significance in context.)*

<a name="aft-concept"></a>
### Concept Overview

An **Accelerated Failure Time (AFT)** model assumes that covariates act *multiplicatively on time itself*—stretching (decelerating) or shrinking (accelerating) a player's career lifespan relative to a baseline player:

$$T = \frac{T_0}{\Psi(x)} = T_0 e^{x'\beta}$$

where $$\Psi(x) = e^{-x'\beta}$$ is the **Acceleration Factor**. Taking the natural logarithm linearizes this relationship into a Location-Scale regression model on $$\log T$$:

$$\log T = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_p x_p + \sigma \epsilon$$

Here:
* $$\beta_0$$ is the baseline intercept ($$\log$$ scale parameter when all covariates equal 0).
* $$\beta = (\beta_1, \dots, \beta_p)'$$ are the covariate regression coefficients.
* $$\sigma > 0$$ is the scale parameter stretching or compressing dispersion.
* $$\epsilon$$ is the standardized error term whose probability distribution dictates the exact parametric distribution of failure time $$T$$:

<br>

| **AFT Model Name** | **Error Distribution ($$\epsilon$$)** | **Distribution of $$\log T$$** | **Failure Time Distribution ($$T$$)** | **Implied Hazard Shape $$h(t)$$** |
|---|---|---|---|---|
| **Weibull AFT** | Standard Gumbel (Extreme Value) | Gumbel | $$\text{Weibull}\left(\text{shape } \alpha = \frac{1}{\sigma},\; \text{scale } \eta = e^{\beta_0 + x'\beta}\right)$$ | Monotonic: Increasing ($$\alpha > 1$$), Constant ($$\alpha = 1$$), or Decreasing ($$\alpha < 1$$) |
| **Lognormal AFT** | Standard Normal $$\mathcal{N}(0, 1)$$ | Normal | $$\text{LogNormal}\left(\text{meanlog } = \beta_0 + x'\beta,\; \text{sdlog } = \sigma\right)$$ | Non-monotonic Upside-Down Bathtub (UBT): rises to a peak, then declines |

<br>

Testing **Weibull** against **Lognormal** is a classic reliability experiment: does the risk of leaving the NBA climb monotonically every single year a player ages (Weibull with $$\alpha > 1$$), or does it surge early during roster cutdowns and rookie-contract expirations before stabilizing for proven veterans (Lognormal)?

<br>

<a name="aft-fitting"></a>
### Setting the Baseline & Fitting Weibull vs. Lognormal Models

In the first R chunk of `NBA Survival Analysis.Rmd` (**Part a**), we accomplish four sequential tasks:

1. **Relevel `Draft_Tier` to `2nd Round`:** Setting `levels = c("2nd Round", "Late 1st Round", "Lottery")` guarantees that `2nd Round` serves as our $$x = 0$$ baseline. That way, the estimated dummy coefficients directly quantify the longevity boost of moving up into the `Late 1st Round` or the `Lottery`.
2. **Fit Two Parametric AFT Models (`survreg`):** We pass `Surv(Seasons_Played, Status) ~ Draft_Tier + Career_PPG` into `survreg()` with `dist = "weibull"` and `dist = "lognormal"`. Under the hood, `survreg()` uses Newton-Raphson iterations to maximize the right-censored log-likelihood $$\ell(\theta) = \sum_{i=1}^n \left[ \delta_i \ln f(t_i) + (1 - \delta_i) \ln S(t_i) \right]$$ and inverts the Observed Fisher Information matrix $$\hat{\mathbb{I}}_n(\hat{\theta})$$ to compute asymptotic standard errors and Wald $$Z$$-tests ($$Z_0 = \hat{\beta}_k / \text{SE}(\hat{\beta}_k)$$).
3. **Compare Model Fit via AIC:** We call `AIC(aft_weibull, aft_lognorm)` to penalize log-likelihood by parameter count.
4. **Audit Error Assumptions via Deviance Residual Q-Q Plots:** We extract deviance residuals from both fitted models and plot them side-by-side (`par(mfrow = c(1, 2))`) to inspect tail and distributional fit.

<br>

```r
# Load required libraries
library(survival)
library(ggplot2)

# 1. Load Data & Set Baseline
# We set "2nd Round" as the baseline so we can evaluate the "advantage" of higher picks
nba_data <- read.csv("nba_survival_ready.csv")
nba_data$Draft_Tier <- factor(nba_data$Draft_Tier, 
                              levels = c("2nd Round", "Late 1st Round", "Lottery"))

# 2. Fit the AFT Models (Parameter Estimation)
# Weibull AFT Model
aft_weibull <- survreg(Surv(Seasons_Played, Status) ~ Draft_Tier + Career_PPG, 
                       data = nba_data, dist = "weibull")

# Lognormal AFT Model
aft_lognorm <- survreg(Surv(Seasons_Played, Status) ~ Draft_Tier + Career_PPG, 
                       data = nba_data, dist = "lognormal")

# Print summaries to view estimated coefficients and p-values
summary(aft_weibull)
summary(aft_lognorm)

# 3. Model Selection
# We use the Akaike Information Criterion (AIC). 
# The model with the lowest AIC mathematically provides the better fit to the NBA data.
cat("\nAIC Comparison:\n")
AIC(aft_weibull, aft_lognorm)

# 4. Model Diagnostics (Q-Q Plots)
# As demonstrated in Chapter 4, we extract the deviance residuals to check 
# if the chosen distributions accurately capture the error terms.
par(mfrow = c(1, 2)) # Set up a side-by-side plot layout

# Weibull Diagnostics (Checks for Gumbel/Extreme Value distribution of errors)
weibull_res <- residuals(aft_weibull, type = "deviance")
qqnorm(weibull_res, 
       main = "Weibull Deviance Residuals",
       xlab = "Theoretical Normal Quantiles",
       ylab = "Deviance Residuals (NBA Seasons Played)")
qqline(weibull_res, col = "red", lwd = 2)

# Lognormal Diagnostics (Checks for Normal distribution of errors)
lognorm_res <- residuals(aft_lognorm, type = "deviance")
qqnorm(lognorm_res, 
       main = "Lognormal Deviance Residuals",
       xlab = "Theoretical Normal Quantiles",
       ylab = "Deviance Residuals (NBA Seasons Played)")
qqline(lognorm_res, col = "blue", lwd = 2)
```

<br>

Running `summary(aft_weibull)` and `summary(aft_lognorm)` produces the following Maximum Likelihood estimates across our $$n = 1,621$$ NBA careers:

<br>

| **Parameter / Metric** | **Weibull AFT Estimate ($$\text{SE}$$)** | **Weibull Wald $$Z$$ ($$p$$-value)** | **Lognormal AFT Estimate ($$\text{SE}$$)** | **Lognormal Wald $$Z$$ ($$p$$-value)** |
|---|---|---|---|---|
| `(Intercept)` $$\hat{\beta}_0$$ | $$1.03912$$ ($$0.03651$$) | $$28.46$$ ($$< 2 \times 10^{-16}$$) | $$0.64545$$ ($$0.03853$$) | $$16.75$$ ($$< 2 \times 10^{-16}$$) |
| `Draft_TierLate 1st Round` | $$0.20458$$ ($$0.03871$$) | $$5.29$$ ($$1.26 \times 10^{-7}$$) | $$0.35901$$ ($$0.04190$$) | $$8.57$$ ($$< 2 \times 10^{-16}$$) |
| `Draft_TierLottery` | $$0.20567$$ ($$0.04714$$) | $$4.36$$ ($$1.28 \times 10^{-5}$$) | $$0.32768$$ ($$0.05043$$) | $$6.50$$ ($$8.14 \times 10^{-11}$$) |
| `Career_PPG` | $$0.11948$$ ($$0.00440$$) | $$27.18$$ ($$< 2 \times 10^{-16}$$) | $$0.12160$$ ($$0.00450$$) | $$27.03$$ ($$< 2 \times 10^{-16}$$) |
| `Log(scale)` $$\ln \hat{\sigma}$$ | $$-0.59416$$ ($$0.02180$$) | $$-27.25$$ ($$< 2 \times 10^{-16}$$) | $$-0.46024$$ ($$0.02050$$) | $$-22.45$$ ($$< 2 \times 10^{-16}$$) |
| **Scale $$\hat{\sigma}$$** | $$0.55203$$ ($$\hat{\alpha} = 1/\hat{\sigma} = 1.8115$$) | — | $$0.63113$$ | — |
| **Log-Likelihood (Model)** | $$-3342.08$$ (Intercept-only: $$-3946.9$$) | $$\chi^2 = 1209.63$$ ($$\text{df}=3$$) | $$-3303.79$$ (Intercept-only: $$-3931.0$$) | $$\chi^2 = 1254.34$$ ($$\text{df}=3$$) |

<br>

Both overall Likelihood Ratio Tests ($$\Lambda = -2(\ell_0 - \ell_1) \sim \chi^2_3$$) exceed 1,200 ($$p < 2 \times 10^{-16}$$), and every individual covariate Wald test rejects $$H_0: \beta_k = 0$$ at $$\alpha = 0.001$$.

<br>

<a name="aft-selection"></a>
### Model Selection via Akaike Information Criterion (AIC)

To objectively select the winning parametric distribution, we use **Akaike's Information Criterion (AIC)** from Chapter 2 and Chapter 4 of the **STAT 8720 files**:

$$\text{AIC} = -2\ell(\hat{\theta}) + 2k$$

where $$\ell(\hat{\theta})$$ is the maximized log-likelihood and $$k = 5$$ is the total number of estimated parameters ($$\beta_0$$, two `Draft_Tier` indicators, `Career_PPG`, and $$\sigma$$):

<br>

| **Candidate Model** | **Degrees of Freedom ($$k$$)** | **Maximized Log-Likelihood $$\ell(\hat{\theta})$$** | **AIC Score** | **Verdict** |
|---|---|---|---|---|
| `aft_lognorm` (Lognormal AFT) | 5 | $$-3303.79$$ | $$6617.59$$ | **Winner ($$\Delta\text{AIC} = -76.56$$)** |
| `aft_weibull` (Weibull AFT) | 5 | $$-3342.08$$ | $$6694.15$$ | Inferior fit |

<br>

A difference of $$\Delta\text{AIC} > 10$$ already constitutes decisive statistical evidence; a drop of **76.56 AIC points** overwhelmingly confirms that **Lognormal AFT** captures NBA career dynamics far better than Weibull AFT.

Why does Lognormal win so convincingly? Look at the hazard physics:
* In the Weibull model, $$\hat{\sigma} = 0.55203$$ implies a shape parameter $$\hat{\alpha} = 1 / 0.55203 = 1.8115 > 1$$, forcing an **Increasing Failure Rate (IFR)** from Day 1 onward.
* In reality, NBA attrition follows an **Upside-Down Bathtub (UBT)** hazard—a signature property of the Lognormal distribution (as cataloged in Leemis's lifetime distribution table in the STAT 8720 Chapter 2 notes). Exit risk starts low during a player's rookie season, surges sharply around Seasons 2–4 as non-guaranteed deals and rookie team options are declined, and then gradually *decreases* on a conditional basis for battle-tested 8-to-12-year veterans before age eventually catches up.

<br>

<a name="aft-diagnostics"></a>
### Model Diagnostics via Deviance Residual Q-Q Plots

That diagnostic code in Part (a) produces the below side-by-side Q-Q plot comparing Weibull and Lognormal deviance residuals:

<br>

![Weibull and Lognormal AFT Deviance Residual Q-Q Plots](/img/posts/nba-aft-qq-diagnostics.png "Weibull vs. Lognormal AFT Deviance Residual Q-Q Plots")

<br>

Inspecting the two panels confirms our AIC ranking visually:

* **Lognormal Q-Q Plot (Right Panel):** Because $$\log T \sim \text{Normal}$$ under a Lognormal AFT model, deviance residuals (`type = "deviance"`) should align closely along a straight normal Q-Q reference line. In our plot, the Lognormal residuals track the blue `qqline` tightly across the central distribution and upper tail, showing only minor lower-tail discretization from players exiting at exactly $$T = 1$$ season.
* **Weibull Q-Q Plot (Left Panel):** The Weibull deviance residuals curve noticeably away from the red reference line in both tails, demonstrating systematic lack-of-fit when forcing a monotonic Weibull failure rate onto NBA careers. *(Methodological note from STAT 8720 Chapter 4: while `residuals(..., type = "deviance")` symmetrizes likelihood residuals compared to raw standardized residuals $$\hat{\epsilon}_i = (\log t_i - \hat{\beta}_0 - x_i'\hat{\beta})/\hat{\sigma}$$, raw Weibull AFT errors follow a **Gumbel** distribution rather than a Normal distribution—so in extended diagnostics one can also plot raw Weibull residuals directly against theoretical Gumbel quantiles $$\log(-\log(1 - p))$$ to check Gumbel linearity.)*

<br>

<a name="aft-interpretation"></a>
### Interpreting AFT Multipliers & Acceleration Factors

In `NBA Survival Analysis.Rmd`, the narrative beneath Part (a) explains the directional meaning of the `"Value"` column ($$\hat{\beta}_j$$):

* When $$\beta_j > 0$$ (which yields an Acceleration Factor $$\Psi(x) = e^{-x'\beta} < 1$$), time to career exit is *decelerated*—meaning **expected survival time in the NBA increases** relative to the baseline (`2nd Round`, or lower `Career_PPG`).
* When $$\beta_j < 0$$ ($$\Psi(x) > 1$$), time to career exit is *accelerated*—meaning **expected survival time decreases**.

To translate $$\hat{\beta}_j$$ into exact multiplicative effects on NBA career duration (since $$\frac{E[T \mid x_j + 1]}{E[T \mid x_j]} = e^{\beta_j}$$, and likewise for median survival time $$\eta = e^{\beta_0 + x'\beta}$$), we exponentiate each Lognormal AFT coefficient:

<br>

| **Covariate** | **Lognormal $$\hat{\beta}_j$$** | **Time Ratio ($$e^{\hat{\beta}_j}$$)** | **Acceleration Factor ($$\Psi = e^{-\hat{\beta}_j}$$)** | **Contextual NBA Interpretation (Holding Other Factors Constant)** |
|---|---|---|---|---|
| **Intercept ($$\hat{\beta}_0$$)** | $$0.64545$$ | $$1.9068\text{ seasons}$$ | — | Baseline median survival time for a 2nd-Round pick scoring 0 PPG is $$e^{0.64545} \approx 1.91$$ seasons (mean $$e^{\hat{\beta}_0 + \hat{\sigma}^2/2} \approx 2.33$$ seasons). |
| **Late 1st Round** *(vs. 2nd Round)* | $$0.35901$$ | $$1.4319$$ | $$0.6984$$ | Multiplies expected/median career duration by **$$1.4319\times$$ (+43.19% longer career)** compared to an equally productive 2nd-Round pick ($$p < 0.0001$$). |
| **Lottery Pick** *(vs. 2nd Round)* | $$0.32768$$ | $$1.3878$$ | $$0.7206$$ | Multiplies expected/median career duration by **$$1.3878\times$$ (+38.78% longer career)** compared to an equally productive 2nd-Round pick ($$p < 0.0001$$). |
| **Career PPG** *(per +1.0 PPG)* | $$0.12160$$ | $$1.1293$$ | $$0.8855$$ | Each additional **1.0 point per game** multiplies expected/median career duration by **$$1.1293\times$$ (+12.93% longer career)** ($$p < 0.0001$$). A +5 PPG jump multiplies career length by $$e^{5 \times 0.12160} = 1.8368\times$$ (+83.7%)! |

<br>

> **Key Statistical Catch on Exponentiating $$\hat{\beta}$$:** Notice that $$\hat{\beta}_{\text{Lottery}} = 0.32768$$ lives on the **log-seasons** scale ($$\log T$$). We must exponentiate it ($$e^{0.32768} = 1.3878$$) before interpreting it as a multiplicative factor on seasons played—multiplying career duration directly by the raw log-coefficient $$0.32768$$ would mistakenly imply a 67% *shorter* career, contradicting $$\hat{\beta} > 0$$!
>
> **Why is `Late 1st Round` ($$1.43\times$$) slightly above `Lottery` ($$1.39\times$$) when holding PPG constant?** Because `Career_PPG` is controlled in the model! Unconditionally, Lottery picks play far longer than Late 1st-Rounders because Lottery picks average much higher scoring (`10.72 PPG` vs. `6.75 PPG`). Once we hold `Career_PPG` fixed—comparing, say, a *disappointing* 6 PPG Lottery pick against a *solid* 6 PPG Late 1st-Round role player—both benefited from guaranteed 4-year first-round rookie contracts, and the Late 1st-Rounder who met role-player expectations survives at least as long as an underperforming Lottery pick.

---

<a name="cox-ph-model"></a>
# Semiparametric Regression: Cox Proportional Hazards Model

*(Solves **Part b** of `NBA Survival Analysis Question.pdf`: Fit a Cox proportional hazards model, perform parameter estimation and model diagnostics, and interpret parameters and covariate significance in context.)*

<a name="cox-concept"></a>
### Concept Overview & Partial Likelihood

While AFT models require choosing a specific parametric distribution for $$T$$, David Cox's (1972) **Proportional Hazards (Cox-PH)** model takes a **semiparametric** approach—modeling the instantaneous exit rate (hazard function) $$h(t \mid x)$$ as:

$$h(t \mid x) = h_0(t)\Psi(x) = h_0(t) e^{x_1\beta_1 + x_2\beta_2 + \dots + x_p\beta_p}$$

This formulation separates time from covariates:
* **Nonparametric Baseline Hazard $$h_0(t)$$:** Left completely unspecified! It can rise, fall, or ripple across NBA contract milestones without any distributional assumption.
* **Parametric Covariate Link $$e^{x'\beta}$$:** Scales the baseline hazard multiplicatively. Because $$h_0(t)$$ cancels out when comparing two players $$x_{(1)}$$ and $$x_{(2)}$$, their **Hazard Ratio (HR)** is constant over time:

$$\text{HR} = \frac{h(t \mid x_{(2)})}{h(t \mid x_{(1)})} = \frac{h_0(t)e^{x_{(2)}'\beta}}{h_0(t)e^{x_{(1)}'\beta}} = e^{(x_{(2)} - x_{(1)})'\beta}$$

How does R estimate $$\beta$$ without knowing $$h_0(t)$$? As derived in `CoxPH_PartialLikelihood.pdf` from the **STAT 8720 files**, Cox constructs a **Partial Likelihood** over all observed career exits. At each distinct exit season $$t_j$$, given that an exit occurred among the **Risk Set** $$R(t_j) = \{i : T_i \ge t_j\}$$ (all players still active entering season $$t_j$$), the conditional probability that player $$(j)$$ exited is:

$$L(\beta) = \prod_{j=1}^{k} \frac{e^{x_{(j)}'\beta}}{\sum_{i \in R(t_j)} e^{x_i'\beta}}$$

Notice two elegant properties from our course derivations:
1. $$h_0(t_j)$$ cancels cleanly out of numerator and denominator!
2. **Right-censored players ($$\delta_i = 0$$)** never appear in the numerator, yet they remain inside the risk-set denominator $$\sum_{i \in R(t_j)} e^{x_i'\beta}$$ for every season up to their censoring time. And because discrete NBA seasons (`1, 2, ..., 22`) produce many tied exit times, `survival::coxph()` automatically uses the **Efron approximation**—which adjusts risk-set denominators across tied exits with far less bias than the simpler Breslow approximation while avoiding the $$d_j!$$ combinatorial cost of the Exact method.

<br>

<a name="cox-fitting"></a>
### Model Fitting & Hazard Ratio Estimation

In the second R chunk of `NBA Survival Analysis.Rmd` (**Part b**), we fit the Cox-PH model with `coxph()`, test the proportional hazards assumption for each individual dummy/continuous term using `cox.zph(cox_fit, terms = FALSE)`, and generate a $$1 \times 3$$ panel of **Scaled Schoenfeld Residual** plots across NBA seasons played:

<br>

```r
# 1. Fit the Cox Proportional Hazards Model
cox_fit <- coxph(Surv(Seasons_Played, Status) ~ Draft_Tier + Career_PPG, 
                 data = nba_data)

# Parameter Estimation Summary
cat("\n--- Cox PH Parameter Estimation ---\n")
summary(cox_fit)

# 2. Model Diagnostics: Test the Proportional Hazards Assumption
ph_test <- cox.zph(cox_fit, terms = FALSE)
cat("\n--- Proportional Hazards Assumption Test ---\n")
print(ph_test)

# 3. Visual Diagnostics: Plot Scaled Schoenfeld Residuals
# Setting up a 1x3 grid to evaluate the hazard relationships 
# over specific time intervals within the generated grids
par(mfrow = c(1, 3)) 

plot(ph_test[1], 
     main = "PH Test: Late 1st Round",
     xlab = "Time (NBA Seasons Played)", 
     ylab = "Scaled Schoenfeld Residuals",
     lwd = 2, col = "blue")

plot(ph_test[2], 
     main = "PH Test: Lottery Pick",
     xlab = "Time (NBA Seasons Played)", 
     ylab = "Scaled Schoenfeld Residuals",
     lwd = 2, col = "red")

plot(ph_test[3], 
     main = "PH Test: Career PPG",
     xlab = "Time (NBA Seasons Played)", 
     ylab = "Scaled Schoenfeld Residuals",
     lwd = 2, col = "darkgreen")

# Reset plotting window to default
par(mfrow = c(1, 1))
```

<br>

Executing `summary(cox_fit)` on our $$n = 1,621$$ players (1,263 exit events) yields strong, highly concordant parameter estimates:

<br>

| **Covariate** | **Coef ($$\hat{\beta}_j$$)** | **Hazard Ratio $$\exp(\hat{\beta}_j)$$** | **$$\text{SE}(\hat{\beta}_j)$$** | **Wald $$z$$** | **$$p$$-value** | **95% CI for HR** |
|---|---|---|---|---|---|---|
| `Draft_TierLate 1st Round` | $$-0.35681$$ | $$0.6999$$ | $$0.06808$$ | $$-5.241$$ | $$1.60 \times 10^{-7}$$ | $$[0.6125,\; 0.7998]$$ |
| `Draft_TierLottery` | $$-0.42024$$ | $$0.6569$$ | $$0.08253$$ | $$-5.092$$ | $$3.55 \times 10^{-7}$$ | $$[0.5588,\; 0.7722]$$ |
| `Career_PPG` | $$-0.23201$$ | $$0.7929$$ | $$0.00914$$ | $$-25.371$$ | $$< 2 \times 10^{-16}$$ | $$[0.7789,\; 0.8073]$$ |

<br>

* **Model Concordance ($$C$$-index):** $$0.819$$ ($$\text{SE} = 0.006$$), indicating that across all comparable pairs of NBA players, this three-term model correctly ranks career survival order **81.9% of the time**.
* **Global Model Significance:** Likelihood Ratio Test $$= 1200$$ on $$3\text{ df}$$ ($$p < 2 \times 10^{-16}$$); Wald Test $$= 801.7$$ ($$p < 2 \times 10^{-16}$$); Score (Log-Rank) Test $$= 997.4$$ ($$p < 2 \times 10^{-16}$$).

*(Notice how the signs cleanly mirror AFT! Because higher survival time means lower exit risk, positive AFT coefficients $$\hat{\beta}_{\text{AFT}} > 0$$ correspond directly to negative Cox hazard coefficients $$\hat{\beta}_{\text{Cox}} < 0$$.)*

<br>

<a name="cox-diagnostics"></a>
### Testing the Proportional Hazards Assumption (Schoenfeld Residuals)

A Cox model's central assumption is that Hazard Ratios remain constant over time ($$\beta(t) = \beta$$). As taught in STAT 8720 Chapter 4 (and demonstrated on the `veteran` dataset where Karnofsky score violated PH), `cox.zph()` tests $$H_0: \rho = 0$$ (zero correlation between scaled Schoenfeld residuals and transformed survival time) against $$H_1: \rho \neq 0$$ (time-varying hazard ratios).

Setting `terms = FALSE` evaluates `Late 1st Round`, `Lottery`, and `Career_PPG` individually:

<br>

| **Term** | **Chi-Square ($$\chi^2$$)** | **df** | **$$p$$-value** | **Diagnostic Conclusion ($$\alpha = 0.05$$)** |
|---|---|---|---|---|
| `Draft_TierLate 1st Round` | $$26.86$$ | 1 | $$2.19 \times 10^{-7}$$ | Reject PH ($$p < 0.05$$): Effect attenuates over time |
| `Draft_TierLottery` | $$28.59$$ | 1 | $$8.95 \times 10^{-8}$$ | Reject PH ($$p < 0.05$$): Effect attenuates over time |
| `Career_PPG` | $$6.36$$ | 1 | $$0.0117$$ | Mild PH departure ($$p < 0.05$$) across extreme career lengths |
| **GLOBAL** | $$38.30$$ | 3 | $$2.44 \times 10^{-8}$$ | **Non-proportional hazards present** |

<br>

The $$1 \times 3$$ visual diagnostic code in Part (b) produces the below Scaled Schoenfeld Residual plot across NBA seasons played:

<br>

![Cox PH Scaled Schoenfeld Residual Diagnostics](/img/posts/nba-cox-schoenfeld-residuals.png "Cox PH Scaled Schoenfeld Residuals Across NBA Seasons Played")

<br>

Why do the three Schoenfeld residual curves drift across time, and why does that actually make *complete basketball sense*?

* **Rookie-Contract Shielding Fades Over Time (Left & Center Panels):** In Seasons 1–4, first-round draft status (`Late 1st Round` in blue and `Lottery Pick` in red) confers massive protection ($$\beta(t)$$ strongly negative) because NBA collective bargaining rules grant first-round picks guaranteed rookie-scale contracts and team options, whereas 2nd-rounders can be waived cheaply at any moment. By Season 8 or Season 12, however, nobody stays on an NBA roster because they were drafted 10th overall a decade ago! Once a 2nd-rounder like Nikola Jokić, Draymond Green, or Manu Ginóbili survives to Year 8, draft pedigree ceases to protect anyone—so $$\beta(t)$$ trends upward toward 0 as time progresses.
* **Scoring Stabilization (Right Panel):** `Career_PPG` (dark green) stays consistently negative across the entire career span, showing only slight curvature in late veteran seasons where aging stars retire voluntarily despite high career scoring averages.
* **Practical Takeaway:** The Cox Hazard Ratios reported here represent **time-averaged relative risks** across an NBA career, while our **Lognormal AFT model** from Part (a) remains completely valid without requiring proportional hazards.

<br>

<a name="cox-interpretation"></a>
### Interpreting Cox Hazard Ratios

As explained in the narrative beneath Part (b) of `NBA Survival Analysis.Rmd`, the `"exp(coef)"` column gives the **Hazard Ratio ($$\text{HR} = e^{\hat{\beta}_j}$$ )**:

* **$$\text{HR} < 1$$ ($$\hat{\beta}_j < 0$$):** Decreases the instantaneous risk of career exit relative to the baseline (`2nd Round`, or lower `Career_PPG`), prolonging NBA survival. The percentage reduction in exit hazard is $$(1 - \text{HR}) \times 100\%$$.
* **$$\text{HR} > 1$$ ($$\hat{\beta}_j > 0$$):** Increases the instantaneous risk of career exit.

Applying this to our three significant predictors ($$p < 0.0001$$ for all three):

1. **`Career_PPG` ($$\text{HR} = 0.7929$$, 95% CI $$[0.7789, 0.8073]$$):** Holding draft tier constant, every **1-point increase** in career scoring average multiplies instantaneous exit hazard by $$0.7929$$—**reducing the risk of career termination by $$20.71\%$$** ($$1 - 0.7929 = 0.2071$$).
2. **`Draft_TierLottery` ($$\text{HR} = 0.6569$$, 95% CI $$[0.5588, 0.7722]$$):** Holding `Career_PPG` constant, a Lottery pick faces **$$0.6569\times$$ the instantaneous exit risk** of an equally productive 2nd-Round pick—a **34.31% reduction** in career-ending hazard.
3. **`Draft_TierLate 1st Round` ($$\text{HR} = 0.6999$$, 95% CI $$[0.6125, 0.7998]$$):** Holding `Career_PPG` constant, a Late 1st-Round pick faces **$$0.6999\times$$ the instantaneous exit risk** of an equally productive 2nd-Round pick—a **30.01% reduction** in career-ending hazard.

---

<a name="profile-curves"></a>
# Visualizing Player Profiles: Survival & Hazard Curves

*(Solves **Part c** of `NBA Survival Analysis Question.pdf`: Plot Survival functions and hazard functions based on the findings for a specific set of covariate values of your choice.)*

<a name="profile-grid"></a>
### Comparing Archetypes: Lottery Scorer vs. 2nd-Round Role Player

Regression tables quantify marginal effects, but decision-makers think in **player archetypes**. Following the exact `survfit(fit_coxph, newdata = ...)` + `ggsurvplot()` workflow demonstrated on the `veteran` and `lung` datasets in the **STAT 8720 files** (Chapter 4 slides 86–87), Part (c) of `NBA Survival Analysis.Rmd` defines a two-player covariate grid (`pred_grid_coxph`):

* **Profile 1 — The High-Pedigree Starter (`Draft_Tier = "Lottery"`, `Career_PPG = 15`):** Think of a dependable Lottery starter averaging 15 points a night.
* **Profile 2 — The 2nd-Round Fringe Rotation Player (`Draft_Tier = "2nd Round"`, `Career_PPG = 5`):** Think of a 2nd-round bench piece averaging 5 points per game.

Under the Cox-PH relationships $$S(t \mid x) = [S_0(t)]^{\exp(x'\beta)}$$ and $$H(t \mid x) = H_0(t)\exp(x'\beta)$$, `survfit()` estimates the baseline cumulative hazard $$\hat{H}_0(t)$$ and scales it for each player profile. We plot the **Estimated Survival Probability** $$S(t)$$ alongside the **Estimated Cumulative Hazard** $$H(t) = \int_0^t h(u)\,du = -\ln S(t)$$ (`fun = "cumhaz"`), arranged side-by-side with `grid.arrange()`:

<br>

```r
library(survminer)
library(gridExtra) # Used to arrange plots in a grid

# 1. Define a specific set of covariate values (Player Profiles)
# We create a 'newdata' grid comparing two distinct types of players
pred_grid_coxph <- data.frame(
  Draft_Tier = factor(c("Lottery", "2nd Round"), 
                      levels = c("2nd Round", "Late 1st Round", "Lottery")),
  Career_PPG = c(15, 5)
)

# 2. Generate the estimated curves using the Cox PH model from Part b
# (Assumes cox_fit and nba_data are still in your environment)
fit_curves <- survfit(cox_fit, newdata = pred_grid_coxph)

# 3. Create the Survival Function Plot
plot_survival <- ggsurvplot(
  fit_curves,
  data = nba_data,
  conf.int = FALSE,
  legend = "bottom",
  font.legend = 8,
  legend.title = "Player Profile",
  legend.labs = c("Lottery\n (15 PPG)", "2nd Round\n (5 PPG)"),
  ggtheme = theme_minimal(),
  title = "Estimated Survival Probability",
  xlab = "Time (Seasons Played)",
  ylab = "Survival Probability S(t)"
)

# 4. Create the Hazard Function Plot
# Using fun = "cumhaz" to plot the Cumulative Hazard, as demonstrated in Chapter 4
plot_hazard <- ggsurvplot(
  fit_curves,
  data = nba_data,
  fun = "cumhaz",
  conf.int = FALSE,
  legend = "bottom",
  font.legend = 8,
  legend.title = "Player Profile",
  legend.labs = c("Lottery\n (15 PPG)", "2nd Round\n (5 PPG)"),
  ggtheme = theme_minimal(),
  title = "Estimated Cumulative Hazard",
  xlab = "Time (Seasons Played)",
  ylab = "Cumulative Hazard H(t)"
)

# 5. Arrange plots within a generated grid panel to compare the relationships
grid.arrange(plot_survival$plot, plot_hazard$plot, ncol = 2)
```

<br>

Running that code generates our side-by-side Survival Probability and Cumulative Hazard comparison plot:

<br>

![Estimated Survival Probability and Cumulative Hazard Curves by NBA Player Profile](/img/posts/nba-cox-survival-hazard-curves.png "Estimated Survival Probability S(t) and Cumulative Hazard H(t) by Player Profile")

<br>

<a name="profile-interpretation"></a>
### Interpreting the Estimated Survival & Cumulative Hazard Plots

Evaluating `fit_curves` at key NBA career milestones reveals just how dramatically draft pedigree and scoring compound over time. Between these two profiles, the combined log-hazard difference is $$-0.42024 + 10(-0.23201) = -2.7403$$, meaning the 15 PPG Lottery pick carries **only $$6.45\%$$ ($$e^{-2.7403} = 0.0645$$) of the instantaneous exit hazard** of the 5 PPG 2nd-Rounder—or conversely, the 2nd-Round bench player faces **$$15.5\times$$ higher exit hazard** at every season!

<br>

| **Milestone ($$t$$ Seasons)** | **Lottery (15 PPG) Survival $$\hat{S}(t)$$** | **Lottery (15 PPG) Cum. Hazard $$\hat{H}(t)$$** | **2nd Round (5 PPG) Survival $$\hat{S}(t)$$** | **2nd Round (5 PPG) Cum. Hazard $$\hat{H}(t)$$** |
|---|---|---|---|---|
| **Year 1** *(Rookie Season)* | $$99.1\%$$ | $$0.009$$ | $$87.3\%$$ | $$0.136$$ |
| **Year 4** *(End of Rookie Scale)* | $$96.1\%$$ | $$0.040$$ | $$54.1\%$$ | $$0.614$$ |
| **Year 5** *(Second Contract)* | $$94.7\%$$ | $$0.054$$ | $$43.2\%$$ | $$0.840$$ |
| **Year 10** *(Veteran Decade Mark)* | $$81.4\%$$ | $$0.206$$ | $$4.1\%$$ | $$3.190$$ |
| **Year 15** *(Long-Term Veteran)* | $$42.1\%$$ | $$0.866$$ | $$< 0.01\%$$ | $$13.420$$ |

<br>

*(For comparison, projecting these exact same two profiles through our winning **Lognormal AFT** model from Part a predicts a median survival of **16.37 seasons** for the 15 PPG Lottery pick versus **3.50 seasons** for the 5 PPG 2nd-Round pick!)*

Look at the stark divergence captured by the two panels above:
* **Survival Curve $$S(t)$$ (Left Panel):** The **2nd-Round (5 PPG)** step curve plunges steeply through the first five years—crossing the $$50\%$$ median survival threshold between Seasons 4 and 5, with barely $$4.1\%$$ surviving to Year 10. By contrast, the **Lottery (15 PPG)** curve stays nearly flat above $$94\%$$ through Year 5, retains an $$81.4\%$$ survival probability at Year 10, and does not cross $$50\%$$ median survival until **Season 14–15**!
* **Cumulative Hazard Curve $$H(t)$$ (Right Panel):** Remembering from STAT 8720 Chapter 1 that $$H(t)$$ measures total accumulated risk up to time $$t$$, the **2nd-Round (5 PPG)** cumulative hazard rockets upward past $$3.19$$ by Year 10 and above $$13.4$$ by Year 15, whereas the **Lottery (15 PPG)** profile accumulates less than $$0.87$$ total hazard across a 15-year career.

---

<a name="application-findings"></a>
# Executive Findings & Front-Office Application

*(Solves **Part d** of `NBA Survival Analysis Question.pdf`: Write a short report on your findings—synthesizing Parts a, b, and c with exact, properly exponentiated parameter interpretations.)*

1. **Study Design & Censoring Framework:** This reliability study applied parametric Accelerated Failure Time (AFT) and semiparametric Cox Proportional Hazards (Cox-PH) regression to $$n = 1,621$$ NBA draftees (1990–2021) to identify the primary drivers of NBA career longevity. The time-to-event variable $$T$$ measures total NBA seasons played (`Seasons_Played`), treating the 358 players still active in 2022 as right-censored observations ($$\delta_i = 0$$) alongside 1,263 completed careers ($$\delta_i = 1$$). Both models evaluated continuous scoring production (`Career_PPG`) and categorical draft pedigree (`Draft_Tier`: **2nd Round [baseline]**, **Late 1st Round**, and **Lottery**).

2. **Parametric Model Selection (Lognormal Beats Weibull):** Comparing parametric AFT candidates, **Lognormal AFT** ($$\text{AIC} = 6617.59$$) decisively outperformed **Weibull AFT** ($$\text{AIC} = 6694.15$$, $$\Delta\text{AIC} = 76.56$$) and adhered much more closely to its theoretical quantile reference line in deviance residual Q-Q diagnostics. Substantively, Lognormal's non-monotonic hazard accurately reflects how NBA exit risk surges around rookie-contract expiration (Seasons 2–4) before stabilizing among established veterans, whereas Weibull forces a monotonically increasing hazard rate ($$\hat{\alpha} = 1.81$$).

3. **Impact of On-Court Scoring (`Career_PPG`):** Scoring production is the dominant predictor of NBA survival ($$p < 2 \times 10^{-16}$$ in all models). In the Lognormal AFT model, every **1-point increase in Career PPG** ($$\hat{\beta} = 0.12160$$) multiplies expected/median career duration by $$e^{0.12160} = 1.1293$$ (**+12.93% longer career**, holding draft tier fixed). Consistently, in the Cox-PH model, each additional PPG ($$\hat{\beta} = -0.23201$$, $$\text{HR} = 0.7929$$) **reduces instantaneous career-exit risk by 20.71%**.

4. **Impact of Draft Pedigree (`Draft_Tier`) & Contract Runway:** Higher draft selection significantly extends NBA longevity even at identical scoring averages ($$p < 0.0001$$). Relative to a **2nd-Round pick** (picks 31–60), being a **Lottery pick** (picks 1–14, $$\hat{\beta} = 0.32768$$) multiplies expected career duration by **$$e^{0.32768} = 1.3878$$ (+38.78% longer career)** in the Lognormal AFT model and lowers instantaneous career-exit risk to **$$0.6569\times$$ that of a 2nd-Rounder (-34.31% lower hazard)** in the Cox-PH model. Similarly, **Late 1st-Round picks** (picks 15–30) achieve a **$$1.4319\times$$ career-duration multiplier** ($$\text{HR} = 0.6999$$), underscoring the protective value of guaranteed first-round rookie-scale contracts—while Schoenfeld residual diagnostics confirm that this draft-pedigree shield is strongest early in a player's career and fades once players reach veteran status.

---

<a name="growth-next-steps"></a>
# Growth & Next Steps

While this pipeline thoroughly answers all four exam tasks in `NBA Survival Analysis Question.pdf`, extending it into a front-office decision tool opens up four exciting avenues:

* **Time-Varying Cox Models for Rookie Contract Windows:** Because `cox.zph()` revealed that `Draft_Tier` violates proportional hazards over a 20-year span ($$p < 0.0001$$), splitting follow-up time via `survSplit()` into *Rookie Contract Era ($$t \le 4$$)* versus *Veteran Free-Agency Era ($$t > 4$$)*—or using `strata(Draft_Tier)`—would isolate exactly when front-office sunk-cost bias expires.
* **Expanding the Parametric & Covariate Space:** `nba_survival_ready.csv` also contains `Career_MPG` and `Career_Win_Shares`, while `draft-data-20-years.csv` includes efficiency metrics (`BPM`, `VORP`, `WS/48`, `3P%`). Testing a **Log-logistic AFT** model (which also permits upside-down bathtub hazards and proportional odds) and checking variance inflation factors (multicollinearity) between `Career_PPG`, `Career_MPG`, and `WS/48` would sharpen predictions for defensive specialists who score 5 PPG but play 28 MPG.
* **Plotting Direct Instantaneous Hazards $$h(t)$$ Alongside $$H(t)$$:** Pairing our Cox cumulative hazard curves $$H(t)$$ with analytical Lognormal AFT instantaneous hazard curves $$h(t) = f(t)/S(t)$$ (as coded in STAT 8720 Chapter 4) lets scouts pinpoint the exact peak-attrition season for each draft tier.
* **Eliminating Retrospective Look-Ahead Bias:** Because `Career_PPG` is averaged over a player's *entire* career, longevity and peak prime seasons can feed back into career PPG. Rebuilding the dataset with **Rookie-Year PPG** (or time-dependent annual PPG $$x_i(t)$$) and incorporating a Stage-1 model for the 247 zero-season draftees would turn this descriptive reliability study into a true draft-night forecasting engine!
