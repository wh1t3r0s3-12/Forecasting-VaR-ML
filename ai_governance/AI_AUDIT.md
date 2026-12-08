# AI Error Auditing & Verification Log

**Project:** Forecasting Value at Risk with Machine Learning  
**Group:** Raphaël POUNGAVANON & Rémi KORDEK — ESILV A4, Financial Engineering (IF4)

This audit documents **5 concrete flaws and analytical traps** caught while verifying AI-assisted code, diagnostics, and visualizations across the pipeline (minimum 1 entry per student), with root-cause analysis and verified fixes.

---

## Flaw 1 — Misdiagnosing S&P 500 Zero-Volume Outliers & Holiday Mismatch (`02_eda_processing.ipynb`)

* **Caught & Fixed By:** Raphaël POUNGAVANON
* **Affected File:** `notebooks/02_eda_processing.ipynb`
* **Severity:** Medium-High (Data Integrity & Tail-Risk Preservation)

### What Happened / AI Flaw
During EDA, an initial generic cleaning suggestion recommended standard outlier filtering (e.g., clipping/dropping extreme rows via IQR/z-score) and a default merge on `SP500.csv` and `VIX.csv`, while overlooking that `sp["Volume"].min() == 0` is *not* flagged by `isna()`.

### Root-Cause Analysis
1. In VaR modelling, **extreme return outliers are real market crashes** (2008, March 2020) — dropping or winsorizing them would destroy the 1% tail we are trying to forecast.
2. Conversely, `Volume == 0` on the S&P 500 is a genuine Yahoo Finance feed artifact (invisible to `isna()`), and the 2 extra rows in `VIX.csv` (`2026-05-25` Memorial Day, `2026-09-07` Labor Day) are US federal holidays where the S&P 500 is not priced.

### Verified Fix
* Kept **all** extreme return observations intact (preserving the true empirical kurtosis of `10.84` and 1% quantile of `-3.46%`).
* Replaced only the S&P 500 zero-volume artifacts using forward-fill (`sp["Volume"] = sp["Volume"].replace(0, np.nan).ffill()`), dropped VIX volume (always `0`), and aligned calendars via `sp.join(vix, how="inner")`.
* **Verification:** Confirmed `sp.describe()` minimum volume rose from `0` to `3.56e8` and `dataset.csv` has `6,702` aligned rows with zero `NaN` values.

---

## Flaw 2 — Over-Optimistic AI Interpretation of Non-Linear ML & Missing Extrapolation Diagnosis (`04_ml_models.ipynb`)

* **Caught & Fixed By:** Raphaël POUNGAVANON
* **Affected Files:** `notebooks/04_ml_models.ipynb`, `report/`
* **Severity:** High (Analytical Rigor / Statistical Interpretation)

### What Happened / AI Flaw
When asked to interpret the comparison between Linear Quantile Regression and Gradient Boosting (`loss="quantile"`), the AI initially framed Gradient Boosting as a competitive non-linear improvement simply because its pinball loss (`0.000427`) beat the historical baseline (`0.000605`), and suggested tuning deeper trees to improve crisis fit.

### Root-Cause Analysis
Focusing only on average pinball loss vs. baseline masked two critical facts:
1. GBR's violation rate on CV (`1.91%`) and test (`1.62%`) sits **outside** our 0.7%–1.5% target band and is later **rejected** by Kupiec ($p = 0.0178$) and the Basel traffic light (Red zone, 10 violations).
2. Making trees deeper *worsens* overfitting on rare 1% crash days; the fundamental limitation is that piecewise-constant trees **cannot extrapolate** linearly when VIX spikes above training-fold levels.

### Verified Fix
* Kept conservative tree regularization (`max_depth` in `[2, 3]`, `min_samples_leaf` in `[20, 50]`), verified via 5-fold `TimeSeriesSplit` CV inside a leak-free `Pipeline` for Linear QR.
* Documented the honest negative finding directly in `04_ml_models.ipynb` and the report: **Linear QR outperforms GBR**, and the VIX feature — not non-linear tree complexity — drives the gain.

---

## Flaw 3 — Sign-Convention & Misaligned Violation Markers in Result Plotting (`04_ml_models.ipynb`)

* **Caught & Fixed By:** Raphaël POUNGAVANON
* **Affected Files:** `notebooks/04_ml_models.ipynb`, `results/figures/ml_covid_2020.png`
* **Severity:** Medium (Visualization Accuracy)

### What Happened / AI Flaw
An early AI-generated plotting snippet for the 2020 COVID VaR chart plotted VaR as positive losses (`-var_pred`) on the same axis as raw returns `y_test`, and highlighted breaches using `y_test > var_pred` instead of `y_test < var_pred`.

### Root-Cause Analysis
The AI mixed the two competing financial conventions for VaR (positive loss threshold vs. negative return quantile). Because our models output the negative 1% return quantile (e.g., `-0.03`), inverting the comparison or sign misrepresents both the VaR envelope and the exact breach dates.

### Verified Fix
* Standardized all plots on the **negative return quantile** convention (`y_test < var_pred`) and verified visually and programmatically that the plotted violation dots in March 2020 match the exact percentages in `results/metrics/ml_models_by_period.csv` (`22.73%` baseline, `13.64%` Linear QR 9 features / GBR, `9.09%` Linear QR VIX-only).

---

## Flaw 4 — Look-Ahead Bias & Truncated COVID Window on Historical Baseline (`03_baseline.ipynb`) *(To be validated/adjusted by Rémi)*

* **Caught & Fixed By:** Rémi KORDEK
* **Affected Files:** `notebooks/03_baseline.ipynb`, `notebooks/04_ml_models.ipynb`
* **Severity:** Critical (Look-Ahead Bias & Evaluation Distortion)

### What Happened / AI Flaw
The initial baseline code computed `df_test["r"].rolling(250).quantile(0.01)` directly on the `2020–2026` test slice without `.shift(1)`.

### Root-Cause Analysis
Omitting `.shift(1)` leaked day-$t$ returns into day-$t$'s morning VaR forecast, and applying `.rolling(250)` *after* slicing `2020–2026` turned all of 2020 into `NaN`, erasing the March 2020 COVID crash from evaluation.

### Verified Fix
* Computed `df["r"].rolling(250).quantile(ALPHA).shift(1)` on the full historical series before slicing `.loc["2020":].loc[y_test.index]`.
* **Verification:** All 1,731 test days (`2020-01-02` to `2026-11-19`) are retained with zero `NaN` values and strict causal alignment.

---

## Flaw 5 — `NaN` Log-Likelihood Edge Case in Christoffersen Backtest (`05_advanced_models.ipynb`) *(To be validated/adjusted by Rémi)*

* **Caught & Fixed By:** Rémi KORDEK
* **Affected File:** `notebooks/05_advanced_models.ipynb`
* **Severity:** High (Statistical Computation Bug)

### What Happened / AI Flaw
The initial AI implementation of Christoffersen's (1998) independence test evaluated `n11 * np.log(pi11)` directly without guarding zero-probability transitions.

### Root-Cause Analysis
Whenever a model produces zero consecutive violations (`n11 == 0`, so `pi11 == 0.0`), NumPy evaluates `0 * np.log(0.0)` as `0 * -inf = NaN`, silently breaking `LR_ind`, `LR_cc`, and their $\chi^2$ p-values.

### Verified Fix
* Added a `safe_log(z)` helper (`np.log(z) if z > 0 else 0.0`) inside `christoffersen()` and explicitly enforced negative-return breach detection (`violations = var_cols.gt(realised, axis=0)`).
* **Verification:** Cross-checked violation totals (`34, 21, 20, 28`) against `results/metrics/ml_models.csv` (100% match) and verified finite statistics/p-values across all 4 models in `results/metrics/final_summary.csv`.
