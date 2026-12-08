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

## Flaw 4 — AI-Supplied Figures With No Traceable Source (`02_eda_processing.ipynb`, `report/Step_3.md`)

* **Caught & Fixed By:** Rémi KORDEK
* **Affected Files:** `report/Step_3.md`, `notebooks/02_eda_processing.ipynb`
* **Severity:** High (Scientific Integrity & Citation Traceability)

### What Happened / AI Flaw
While drafting the feature-justification paragraph of `Step_3.md`, the assistant supplied
precise statistics to support our volatility features: autocorrelations of `|r|` at several
lags, a correlation of `0.656` between `vol_20` and realised volatility over the following
20 days, and `0.486` between `vol_20` and `|r|` the next day. None of these numbers appeared
anywhere in our notebooks — `02_eda_processing.ipynb` plots autocorrelograms but never prints
their values.

### Root-Cause Analysis
1. The figures were computed by the assistant in its own environment, not in ours, so they
   were unverifiable from our deliverables and could not be defended at the oral.
2. Checking the claim already written in `02_eda_processing.ipynb` — that the autocorrelation
   of `|r|` stays "around 0.3, even after 40 days" — showed it was an eyeball reading of the
   chart that overstates the long-lag value.

### Verified Fix
* Refused to cite any figure not produced by our own code, and rewrote the `Step_3.md`
  justification qualitatively: the autocorrelogram shows `|r|` remaining clearly
  autocorrelated over several tens of days while that of `r` is flat.
* **Verification:** Every number kept in `Step_3.md` and `Step_4.md` can be traced back to a
  cell output or a file in `results/metrics/`.

---

## Flaw 5 — Non-Reproducible Gradient Boosting Results Across Machines (`04_ml_models.ipynb`)

* **Caught & Fixed By:** Rémi KORDEK
* **Affected Files:** `notebooks/04_ml_models.ipynb`, `notebooks/05_advanced_models.ipynb`, `requirements.txt`
* **Severity:** Critical (Reproducibility)

### What Happened / AI Flaw
After re-running `04_ml_models.ipynb` locally to export the daily VaR predictions needed by
notebook 05, the violation matrix returned `34, 21, 20, 27` while the committed
`ml_models.csv` reported `34, 21, 20, 28`. Only the Gradient Boosting model differed.

### Root-Cause Analysis
1. `random_state = 42` guarantees reproducibility within one environment, not across
   environments: a different scikit-learn version can fit a slightly different tree.
2. The three other models are deterministic — an empirical rolling quantile and two convex
   quantile-regression programs with a unique solution — which is why they matched exactly
   and isolated the cause to the estimator rather than to the data or the split.
3. `requirements.txt` listed no versions, although the `README.md` advertised pinned
   dependencies under "Reproducibility". The same root cause had already produced byte-level
   differences in `data/raw/*.csv` between our two machines earlier in the project.

### Verified Fix
* Aligned both environments on `scikit-learn==1.9.1`, restarted the kernel and re-ran
  notebooks 04 and 05 in order.
* Pinned every dependency with `pip freeze > requirements.txt`.
* **Verification:** The violation counts returned `34, 21, 20, 28` on both machines, and the
  downstream backtests were recomputed on the regenerated `var_predictions_test.csv`
  (Gradient Boosting Kupiec p-value moving from `0.0305` to `0.0178`).
