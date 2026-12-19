# Survival Analysis: Parametric and Regression Models

Coursework project in Survival Models at Imperial College London. The analysis compares survival and cumulative hazard estimators under right censoring, then studies covariate effects in time-to-event data from the ACTG 175 clinical trial.

## Methods and results

### 1. Parametric and nonparametric estimation

For 200 observations (157 events and 43 censored observations), the exponential rate was estimated by maximum likelihood, and the Weibull parameters were obtained by numerical likelihood optimisation. Fitted curves were compared with Kaplan-Meier survival estimates and Nelson-Aalen cumulative hazard estimates.

| Estimate | Value |
| --- | ---: |
| Exponential rate | 0.3693 |
| Weibull scale | 2.2908 |
| Weibull shape | 0.6242 |

![Kaplan-Meier estimate and fitted exponential and Weibull survival functions](figures/survival_estimates.png)

The Weibull model better captures the initial decline, but neither parametric model fully reproduces the later survival pattern. See also the [cumulative hazard comparison](figures/cumulative_hazard.png).

### 2. Survival regression

Using 2,139 observations from ACTG 175 (521 events), I compared Weibull accelerated failure time (AFT) and Cox proportional hazards (PH) models with age, baseline CD4 count and treatment group as covariates.

| Covariate | Weibull AFT time ratio | Cox PH hazard ratio |
| --- | ---: | ---: |
| Age (10 years) | 0.9344 | 1.1153 |
| Baseline CD4 (100 cells) | 1.3056 | 0.6639 |
| Group 1 vs 0 | 1.6620 | 0.4553 |
| Group 2 vs 0 | 1.5516 | 0.5059 |
| Group 3 vs 0 | 1.4536 | 0.5603 |

Likelihood ratio tests compared each full model with a model excluding treatment indicators. Diagnostics based on scaled Schoenfeld residuals indicated departures from proportional hazards for baseline CD4 and groups 1 and 2; the fitted hazard ratios must therefore be interpreted cautiously. Excluding three observations with zero baseline CD4 did not materially change the main results.

![Adjusted Cox survival predictions and unadjusted Kaplan-Meier estimates by treatment group](figures/treatment_survival.png)

The Cox curves use fixed median age and CD4 values, whereas Kaplan-Meier curves are unadjusted. The alternative treatment groups were not compared through pairwise significance tests. This is a statistical coursework analysis, not a clinical recommendation.

## Reproduce the analysis

- [parametric_survival.py](parametric_survival.py) — maximum likelihood estimation, Kaplan-Meier and Nelson-Aalen analysis.
- [clinical_trial_survival.py](clinical_trial_survival.py) — descriptive statistics, regression, likelihood ratio tests, PH diagnostics and sensitivity analysis.

The scripts were consolidated from the original coursework notebooks and rerun with the original inputs. Numerical results reproduce the report to its stated precision. The versions in [requirements.txt](requirements.txt) are the reproduction environment (Python 3.12), not a record of the original coursework environment.

From this project directory, install dependencies and run:

```bash
python -m pip install -r requirements.txt
python parametric_survival.py
python clinical_trial_survival.py
```

See [data instructions](data/README.md) before running. Raw data are not included. Figures and aggregate result tables are written to `outputs/`; both scripts also accept `--data` and `--output` paths.

**References:** [ACTG 175 trial paper](https://doi.org/10.1056/NEJM199610103351501); [Stanford MSE 125 dataset source](https://github.com/stanford-mse-125/book/tree/main/data/clinical-trial); [lifelines](https://doi.org/10.21105/joss.01317).
