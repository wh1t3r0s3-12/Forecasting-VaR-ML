# Forecasting Value at Risk with Machine Learning

**Group:** Raphaël POUNGAVANON, Rémi KORDEK — ESILV A4, Financial Engineering (IF4)

## Problem statement
Historical simulation adapts slowly to volatility shocks and underestimates risk at the onset of crises. Can a quantile-regression model conditioned on current volatility correct this lag?

## Data
- **S&P 500** (`^GSPC`) and **VIX** (`^VIX`), daily, January 2000 – November 2026, from Yahoo Finance (`yfinance`)
- Optional: macro-financial series from the FRED API
- Target: tomorrow's log-return r(t+1); the model forecasts its 1 % quantile

## Project structure
```
data/
  raw/            raw downloads (never modified)
  processed/      dataset.csv: cleaned data + features + target
notebooks/
  01_data_collecting.ipynb    download S&P 500 and VIX
  02_eda_processing.ipynb     data quality, EDA, feature engineering
  03_baseline.ipynb           historical simulation VaR + backtesting
  04_ml_models.ipynb          quantile regression models
  05_advanced_models.ipynb    regulatory backtesting (Kupiec, Christoffersen, Basel) and reactivity
results/          figures and metrics
report/
  Step_1.md       topic and problem statement
  Step_2.md       dataset description and justification
  Step_3.md       machine learning problem definition
  Step_4.md       baseline and evaluation strategy
  Report_VaR_ML.tex / .pdf    final scientific report
ai_governance/    CONTRIBUTIONS.md, PROMPT_LOG.md, AI_AUDIT.md
```

## How to run
1. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional, for FRED data) copy `.env.example` to `.env` and add your free FRED API key
   (https://fred.stlouisfed.org/docs/api/api_key.html)
3. Run the notebooks **in order** (01 → 05), from the `notebooks/` folder.
   Each notebook reads the output of the previous one.

## Methodology
- **Chronological split:** Development `2000–2019` (5-fold `TimeSeriesSplit`) / untouched Test `2020–2026` (1,731 trading days), no shuffling
- **Baseline:** historical simulation (250-day rolling window with 1-day lag)
- **Models:** L1-regularised linear quantile regression (all 9 features & VIX-only), gradient boosting (quantile loss)
- **Evaluation:** pinball loss (α = 0.01), violation rate overall and by market regime, Kupiec (1995), Christoffersen (1998), Basel traffic light, and crisis reactivity / normalisation speed
- **Reproducibility:** fixed random seed (`42`), leak-free `Pipeline`, relative paths, pinned dependencies in `requirements.txt`

## Results
Final comparison on the untouched **2020–2026 test set** (1,731 trading days, 1% target):

| Model | Pinball Loss | Violation Rate | Kupiec (p) | Christoffersen (p) | Basel Worst Zone | Days to React / Normalise |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Historical simulation (250d) | 0.000605 | 1.96% (34) | Rejected (0.0004) | Rejected (0.0003) | Red (11) | 16 / 309 |
| **Linear QR (All 9 features)** | **0.000404** (-33.3%) | 1.21% (21) | **Passed (0.3884)** | **Passed (0.2546)** | **Yellow (7)** | **1 / 99** |
| **Linear QR (VIX only)** | **0.000406** (-32.9%) | **1.16% (20)** | **Passed (0.5260)** | **Passed (0.2282)** | **Yellow (6)** | **1 / 99** |
| Gradient Boosting (Quantile) | 0.000427 (-29.5%) | 1.62% (28) | Rejected (0.0178) | Passed (0.0821) | Red (10) | 1 / 88 |

- **By regime (March 2020 / 2022 rate shock):** Historical simulation suffers 22.73% / 3.98% violations vs. **9.09% / 1.20%** for Linear QR (VIX only).
- **Key finding:** Conditioning a linear quantile regression on forward-looking implied volatility (`VIX`, `VIX_range`) cuts pinball loss by 33%, passes every regulatory backtest, eliminates Basel Red-zone breaches, and reacts in 1 day. By contrast, Gradient Boosting is rejected on Kupiec and enters the Red zone because decision trees cannot extrapolate beyond training-set volatility peaks.

See `notebooks/03_baseline.ipynb`, `notebooks/04_ml_models.ipynb`, `notebooks/05_advanced_models.ipynb`, and `results/metrics/final_summary.csv`.

## AI governance
Use of AI assistants is documented in `ai_governance/`.

## References

### VaR models and backtesting
- Engle, R. F., & Manganelli, S. (2001). *Value at risk models in finance* (Working Paper No. 75). European Central Bank. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=356220
- Engle, R. F., & Manganelli, S. (2004) *CAViaR: Conditional Autoregressive Value at Risk by Regression Quantiles* https://pages.stern.nyu.edu/~rengle/CAVIAR.pdf
- Zhang, Y., & Nadarajah, S. (2017). A review of backtesting for value at risk. *Communications in Statistics – Theory and Methods*, 1–24. https://doi.org/10.1080/03610926.2017.1361984

### Machine learning for VaR forecasting
- Petneházi, G. (2021). Quantile convolutional neural networks for Value at Risk forecasting. *Machine Learning with Applications*, 6, 100096. https://doi.org/10.1016/j.mlwa.2021.100096
- Chronopoulos, I., Raftapostolos, A., & Kapetanios, G. (2023). Forecasting Value-at-Risk using deep neural network quantile regression. *Journal of Financial Econometrics*, 1–34. https://doi.org/10.1093/jjfinec/nbad014
- Qiu, Z., Lazar, E., & Nakata, K. (2024). VaR and ES forecasting via recurrent neural network-based stateful models. *International Review of Financial Analysis*, 92, 103102. https://doi.org/10.1016/j.irfa.2024.103102
- Vo, M. (2026). Deep quantile forecasting: Evaluating advanced neural networks for multi-horizon Value-at-Risk. *International Journal of Financial Studies*, 14, 218. https://doi.org/10.3390/ijfs14080218
- Amjad, R., Hassan, A., & Ahmed, Z. (2026). Neural and econometric forecasting of market risk: A comparative Value-at-Risk and Expected-Shortfall analysis across global equity markets. *Risks*, 14, 228. https://doi.org/10.3390/risks14100228

### Feature selection
- Cheng, X. (2024). A comprehensive study of feature selection techniques in machine learning models. *Insights in Computer, Signals and Systems*, 1(1).
