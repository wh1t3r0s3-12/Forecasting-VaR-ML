# AI Prompt Engineering & Guardrails Log

**Project:** Forecasting Value at Risk with Machine Learning  
**Group:** Raphaël POUNGAVANON & Rémi KORDEK — ESILV A4, Financial Engineering (IF4)  
**AI Tools Used:** Generative AI assistants used as engineering and analytical accelerators (diagnosing data anomalies, clarifying statistical results, generating publication-ready charts, and scaffolding backtesting code under human verification).

This log documents **7 high-stakes interactions** across the pipeline (minimum 1 entry per student), showing how initial bare prompts were refined into constrained prompts with explicit schemas, anti-leakage guardrails, and verification checks.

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

## Entry 4 — Choosing the Evaluation Split (`03_baseline.ipynb`)

* **Author:** Rémi KORDEK (Module 2 Owner)
* **Pipeline Stage:** Design of the chronological split before any baseline implementation.

### Iteration 1 (Bare Prompt — Initial Question)
> *"We usually take an 80/20 train/test split. Is that the right choice here?"*

**Why refined:** The answer showed that on a time series the split is a date, not a
proportion: an 80/20 cut would start the test set in July 2021 and place the COVID crash
inside the training data, making our own problem statement untestable.

### Iteration 2 (Follow-up Question — Applied)
> *"But if validation is 2016–2019, there are almost no events in that period. Doesn't that
> make the tuned hyperparameters useless on a stress period?"*

### Outcome & Verification
* Rejected the 80/20 convention and set the cut-off at 2020: Development `2000–2019`
  (4,971 days), Test `2020–2026` (1,731 days, containing both COVID-19 and the 2022 rate
  shock), well above the 250 days required for regulatory backtesting.
* Replaced the fixed validation block with a 5-fold `TimeSeriesSplit` over the whole
  development set, so that hyperparameters are tuned across the 2008 crisis, the 2011
  sovereign crisis and two calm regimes rather than on a single quiet window.
* Documented the departure from the 80/20 convention in the notebook markdown.

---

## Entry 5 — Verifying the Baseline Is Causal (`03_baseline.ipynb`)

* **Author:** Rémi KORDEK (Module 2 Owner)
* **Pipeline Stage:** Historical simulation implementation and leakage control.

### Iteration 1 (Bare Prompt — Initial Request)
> *"Explain why `df["r"].rolling(250).quantile(0.01).shift(1)` is the historical simulation
> baseline — what does each part do?"*

**Why refined:** Before writing the markdown justification required by the project brief, I
needed to be able to defend each operator rather than copy a one-liner, and to check that
restricting the window to the test set would not silently distort the evaluation.

### Iteration 2 (Constrained Prompt — Applied)
> *"Confirm two things about the construction: (1) that `.shift(1)` is what enforces the
> morning-of-day-t information set (only data up to the close of t−1), and (2) that computing
> the rolling window on the full series before slicing `.loc["2020":]` is not data leakage,
> given that the January 2020 window only reads 2019."*

### Outcome & Verification
* Verified that all 1,731 test days are retained (computing the window on the test slice
  alone would have produced 250 `NaN` days and erased the March 2020 crash).
* Cross-checked the first rows of (VaR, realised) by date before trusting any metric, and
  obtained a pinball loss of `0.000605` and a violation rate of `1.96%` (34 violations).

---

## Entry 6 — Reading Results by Market Regime Rather Than on Average (`03_baseline.ipynb`)

* **Author:** Rémi KORDEK (Module 2 Owner)
* **Pipeline Stage:** Interpretation of the baseline evaluation.

### Iteration 1 (Bare Prompt — Initial Question)
> *"All these periods belong to the test set anyway. Why break the violation rate down
> instead of reporting the overall figure?"*

**Why refined:** The overall `1.96%` suggested a mildly optimistic but acceptable model,
which does not answer a problem statement about behaviour during volatility shocks.

### Iteration 2 (Constrained Prompt — Applied)
> *"Decompose the violation rate over five periods defined by known market events (calm
> 2023–2026, 2022 rate shock, COVID Feb–Apr 2020, March 2020), state explicitly whether
> looking at test subsets is legitimate here, and flag any small-sample caveat."*

### Outcome & Verification
* Obtained `1.54%` in calm periods against `22.73%` in March 2020: the average was hiding
  two opposite behaviours.
* Confirmed the periods are defined by market events, not selected after seeing the results,
  and that this decomposition is a reporting tool — never a model-selection criterion, which
  would contaminate the test set.
* Reported in the notebook that March 2020 holds only 22 days and 5 violations, so the
  `22.73%` figure is uncertain, while the 62-day February–April window confirms the direction.

---

## Entry 7 — Building the Kupiec Test Step by Step (`05_advanced_models.ipynb`)

* **Author:** Rémi KORDEK (Module 4 Owner)
* **Pipeline Stage:** Regulatory backtesting implementation.

### Iteration 1 (Bare Prompt — Initial Request)
> *"Explain what the Kupiec test does before giving me any code — I don't know how to code
> this."*

**Why refined:** Pasting a backtesting function I could not explain would have been useless
at the oral defense, and I needed to know the test's limitation before relying on it.

### Iteration 2 (Constrained Prompt — Applied)
> *"Build it in stages on one model first, so I can check each intermediate value: (1) n, x
> and the observed rate, (2) the two log-likelihoods, (3) the LR statistic and its χ²(1)
> p-value. Only once those match, wrap it into a function applied to all four models.
> Also tell me whether this formula comes from a source you verified or from memory."*

### Outcome & Verification
* Verified the intermediate values on the baseline (`n = 1731`, `x = 34`, `p̂ = 0.0196`)
  before generalising, and confirmed the function reproduced them exactly.
* Established that the formula was given from memory, not from a fetched source, and checked
  it against the backtesting review already cited in our bibliography (Zhang & Nadarajah,
  2017) before using it; cited Kupiec (1995) as the primary reference in the notebook.
* Noted the test's limitation in the markdown — it counts violations but ignores their
  distribution over time — which motivated adding the Christoffersen (1998) test.