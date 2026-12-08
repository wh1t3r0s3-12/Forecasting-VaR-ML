# AI Prompt Engineering & Guardrails Log

**Project:** Forecasting Value at Risk with Machine Learning  
**Group:** Raphaël POUNGAVANON & Rémi KORDEK — ESILV A4, Financial Engineering (IF4)  
**AI Tools Used:** Generative AI assistants used as engineering and analytical accelerators (diagnosing data anomalies, clarifying statistical results, generating publication-ready charts, and scaffolding backtesting code under human verification).

This log documents **5 high-stakes interactions** across the pipeline (minimum 1 entry per student), showing how initial bare prompts were refined into constrained prompts with explicit schemas, anti-leakage guardrails, and verification checks.

---

## Entry 1 — Diagnosing S&P 500 Data Anomalies & VIX Alignment (`02_eda_processing.ipynb`)

* **Author:** Raphaël POUNGAVANON (Module 1 Owner)
* **Pipeline Stage:** Data quality inspection and raw series cleaning (`SP500.csv`, `VIX.csv`).

### Iteration 1 (Bare Prompt — Initial Question)
> *"In `sp.describe()` I see strange values on the S&P 500 (`Volume min = 0`) and VIX has 6,765 rows while S&P 500 has 6,763. Is this an error or normal?"*

**Why refined:** Needed a systematic diagnostic rather than a quick yes/no guess — specifically distinguishing genuine market extremes (which must be kept for 1% VaR tail modelling) from Yahoo Finance feed glitches (which must be cleaned without introducing look-ahead bias).

### Iteration 2 (Constrained Prompt — Applied)
> *"Help me verify the raw S&P 500 (`^GSPC`, 6,763 rows) and VIX (`^VIX`, 6,765 rows) CSVs from Yahoo Finance under these constraints:*
> 1. *Inspect `vix.index.difference(sp.index)` to identify the exact extra dates and confirm whether they are US market holidays rather than missing S&P 500 data.*
> 2. *Check why `sp["Volume"].min() == 0` is not flagged by `isna()` and confirm whether forward-filling (`replace(0, np.nan).ffill()`) avoids look-ahead bias (no backward fill).*
> 3. *Confirm that VIX `Volume == 0` everywhere is expected (non-tradeable index) and check OHLC correlation before computing `VIX_range = (High - Low) / Close` and dropping redundant columns.*
> 4. *Never drop extreme negative return outliers — keep all real crash days for 1% VaR estimation."*

### Outcome & Verification
* Identified the 2 extra VIX dates (`2026-05-25` Memorial Day and `2026-09-07` Labor Day) and aligned both series via `sp.join(vix, how="inner")`.
* Fixed S&P 500 zero-volume artifacts via forward-fill (`min` volume updated from `0` to `3.56e8`), dropped VIX volume, and preserved all genuine tail crash days (`6,702` clean rows in `data/processed/dataset.csv`).

---

## Entry 2 — Interpreting ML Quantile Results & Checking Feature/Model Behavior (`04_ml_models.ipynb`)

* **Author:** Raphaël POUNGAVANON (Module 3 Owner)
* **Pipeline Stage:** Interpreting `TimeSeriesSplit` CV outputs, L1 coefficients, and GBR vs. Linear QR results.

### Iteration 1 (Bare Prompt — Initial Clarification)
> *"My Gradient Boosting Quantile model has worse CV pinball loss (0.000417, 1.91% violations) than Linear Quantile Regression (0.000336, 1.16% violations), and L1 sets `vol_20`, `vol_60`, `r`, `r_lag1` to 0. Is there a bug in my code or is this normal?"*

**Why refined:** A generic "it's normal" answer wasn't sufficient; we needed to verify whether the result came from a coding/leakage bug or a genuine financial/statistical mechanism.

### Iteration 2 (Constrained Prompt — Applied)
> *"Audit my `04_ml_models.ipynb` setup (`Pipeline(StandardScaler, QuantileRegressor(quantile=0.01, solver='highs'))` and `GradientBoostingRegressor(loss='quantile', alpha=0.01)` tuned on 5-fold `TimeSeriesSplit` on `2000–2019` dev data) and explain:*
> 1. *Whether L1 setting `vol_20`, `vol_60`, `r`, and `r_lag1` to `0.000000` is statistically consistent with our EDA (high collinearity among volatilities up to 0.87 and near-zero ACF of returns).*
> 2. *Why heavily regularized trees (`max_depth=2`, `min_samples_leaf=50`) still underperform Linear QR at the 1% quantile during crises.*
> 3. *Design a 5-subset dev-only ablation test (`All 9`, `Volatility only`, `Realised only - no VIX`, `VIX only`, `L1 top 4`) to verify VIX's marginal signal without touching `X_test`."*

### Outcome & Verification
* Confirmed no pipeline bug: tree-based models cannot extrapolate linearly when crisis volatility spikes beyond training-fold maxima, and realized rolling volatilities are largely redundant once forward-looking VIX is included.
* Ablation on dev folds confirmed removing VIX worsens CV pinball loss from `0.000336` to `0.000365`, whereas `VIX + VIX_range` alone reaches `0.000326`.

---

## Entry 3 — Generating Audited Result Visualizations (`04_ml_models.ipynb` → `ml_covid_2020.png`)

* **Author:** Raphaël POUNGAVANON (Module 3 Owner)
* **Pipeline Stage:** Visual comparison of VaR trajectories and violations during the 2020 COVID shock.

### Iteration 1 (Bare Prompt — Initial Request)
> *"Plot the 4 VaR models against S&P 500 returns in 2020 and save the figure."*

**Why refined:** Bare plotting prompts often plot unaligned dates, omit explicit violation markers, clutter the full 6-year period so the March 2020 shock is unreadable, or mix positive/negative VaR sign conventions.

### Iteration 2 (Constrained Prompt — Applied)
> *"Generate a publication-ready matplotlib chart (`results/figures/ml_covid_2020.png`) comparing `Historical simulation (250d)`, `Linear QR (All 9 features)`, `Linear QR (VIX only)`, and `Gradient Boosting (Quantile)` against realised next-day returns `y_test` with these constraints:*
> 1. *Zoom specifically on the 2020 COVID shock window so the delayed downward adjustment of the 250-day baseline vs. the immediate reaction of VIX-conditioned models is clearly legible.*
> 2. *Keep the exact negative log-return convention (no sign flip) and verify that highlighted violation points strictly satisfy `y_test < var_pred`.*
> 3. *Use distinct line styles/colors, percentage-formatted y-axis, clear legend, and save with `bbox_inches='tight'` and relative path `../results/figures/ml_covid_2020.png`."*

### Outcome & Verification
* Produced `results/figures/ml_covid_2020.png` directly illustrating why Historical Simulation suffers `22.73%` violations in March 2020 while `Linear QR (VIX only)` adapts immediately and drops to `9.09%`.

---

## Entry 4 — Strict Chronological Split & 250-Day Historical Simulation Baseline (`03_baseline.ipynb`) *(To be validated/adjusted by Rémi)*

* **Author:** Rémi KORDEK (Module 2 Owner)
* **Pipeline Stage:** Evaluation protocol, chronological split, and regulatory baseline.

### Iteration 1 (Bare Prompt — Rejected)
> *"Split dataset.csv 80/20 into train and test, compute a 250-day historical VaR baseline, and evaluate it."*

### Iteration 2 (Constrained Prompt — Applied)
> *"Design the evaluation split and baseline for 1-day 99% VaR ($\alpha = 0.01$) on `data/processed/dataset.csv` under these constraints:*
> 1. *No random shuffling; use a date-based chronological split: Development = `2000–2019`, Test = `2020–2026` (1,731 days, containing both COVID-19 and the 2022 rate shock).*
> 2. *Compute `df["r"].rolling(250).quantile(0.01).shift(1)` on the full series before slicing `.loc["2020":]` to enforce the 1-day lag and preserve early-2020 observations.*
> 3. *Evaluate with mean pinball loss ($\alpha = 0.01$) and violation rate overall and across 5 market regimes."*

### Outcome & Verification
* Saved `results/metrics/baseline.csv` and `baseline_by_period.csv` (Pinball loss = `0.000605`, overall violation rate = `1.96%`, March 2020 = `22.73%`).

---

## Entry 5 — Regulatory Backtesting & Crisis Reactivity (`05_advanced_models.ipynb`) *(To be validated/adjusted by Rémi)*

* **Author:** Rémi KORDEK (Module 4 Owner)
* **Pipeline Stage:** Kupiec, Christoffersen, Basel traffic light, and reactivity metrics.

### Iteration 1 (Bare Prompt — Rejected)
> *"Write Python functions to run Kupiec and Christoffersen VaR backtests and Basel traffic light on var_predictions_test.csv."*

### Iteration 2 (Constrained Prompt — Applied)
> *"Using `results/metrics/var_predictions_test.csv`, implement:*
> 1. *Violation indicator `var_cols.gt(realised, axis=0)` verified against `04_ml_models.ipynb` counts (`34, 21, 20, 28`).*
> 2. *Kupiec (1995) $LR_{uc} \sim \chi^2_1$ and Christoffersen (1998) $LR_{ind} \sim \chi^2_1$, $LR_{cc} \sim \chi^2_2$ with a `safe_log(z)` guard for zero transitions.*
> 3. *Rolling 250-day Basel traffic-light zones (Green 0–4, Yellow 5–9, Red $\ge 10$) and crisis reactivity / post-crisis normalisation delays."*

### Outcome & Verification
* Confirmed both Linear QR models pass Kupiec ($p = 0.3884$ / $0.5260$), Christoffersen ($p = 0.2546$ / $0.2282$), and stay at `0.0%` Basel Red days (reacting in 1 day vs. 16 days for Historical Simulation), exported to `results/metrics/final_summary.csv`.
