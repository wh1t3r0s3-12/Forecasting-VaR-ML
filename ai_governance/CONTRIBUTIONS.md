# Team Contributions & Module Ownership

**Project:** Forecasting Value at Risk with Machine Learning  
**Group:** Raphaël POUNGAVANON & Rémi KORDEK — ESILV A4, Financial Engineering (IF4)  
**Team Size:** 2 students (4 pipeline modules split evenly — 2 modules per student, 50% / 50% workload)

---

## 1. Pipeline Module Ownership Matrix

Each member holds full technical accountability and oral-defense ownership for two distinct modules of the pipeline:

| Module | Scope & Responsibilities | Primary Owner | Secondary / Review | Key Files & Artifacts |
| :--- | :--- | :--- | :--- | :--- |
| **Module 1: Data Collection, EDA & Feature Engineering** | S&P 500 (`^GSPC`) and VIX (`^VIX`) ingestion via `yfinance`, calendar alignment (inner join removing US holidays), zero-volume cleaning, stylized-facts EDA (kurtosis, skewness, volatility clustering), construction of the 9 volatility/return features and next-day target $r_{t+1}$. | **Raphaël POUNGAVANON** | Rémi KORDEK | `notebooks/01_data_collecting.ipynb`<br>`notebooks/02_eda_processing.ipynb`<br>`data/raw/SP500.csv`, `data/raw/VIX.csv`<br>`data/processed/dataset.csv` |
| **Module 2: Chronological Split & Baseline Strategy** | Definition of the strict chronological split (Dev 2000–2019 / Test 2020–2026), 250-day rolling historical simulation baseline with 1-day lag, pinball loss & violation rate evaluation overall and across market regimes (calm, 2022 rate shock, COVID-19). | **Rémi KORDEK** | Raphaël POUNGAVANON | `notebooks/03_baseline.ipynb`<br>`results/metrics/baseline.csv`<br>`results/metrics/baseline_by_period.csv`<br>`results/figures/baseline_covid_2020.png` |
| **Module 3: ML Quantile Regression Models & Tuning** | Leak-free `Pipeline(StandardScaler, ...)` setup, `TimeSeriesSplit` cross-validation on the dev set, training and hyperparameter tuning of Linear Quantile Regression (all 9 features & VIX-only), Gradient Boosting Quantile Regression, feature comparison, and test-set evaluation. | **Raphaël POUNGAVANON** | Rémi KORDEK *(prediction export hook for NB 05)* | `notebooks/04_ml_models.ipynb`<br>`results/metrics/ml_models.csv`<br>`results/metrics/ml_models_by_period.csv`<br>`results/figures/ml_covid_2020.png` |
| **Module 4: Regulatory Backtesting & Reactivity Analysis** | Formal VaR backtesting across all models: Kupiec (1995) POF test, Christoffersen (1998) independence & joint conditional coverage tests, Basel traffic-light zones, crisis reactivity (days to react) and post-crisis normalisation speed (days to normalise). | **Rémi KORDEK** | Raphaël POUNGAVANON | `notebooks/05_advanced_models.ipynb`<br>`results/metrics/kupiec_test.csv`<br>`results/metrics/christoffersen_test.csv`<br>`results/metrics/basel_traffic_light.csv`<br>`results/metrics/reactivity.csv`<br>`results/metrics/final_summary.csv`<br>`results/figures/basel_traffic_light.png`<br>`results/figures/reactivity_2020_2021.png` |

---

## 2. Deliverables, Documentation & Governance Ownership

| Deliverable / Task | Owner | Notes |
| :--- | :--- | :--- |
| **Project Specification Document (LaTeX / PDF)** | **Raphaël POUNGAVANON** | `report/Project_Specification_VaR_ML.tex` & `.pdf` |
| **Intermediate Step Notes (`Step_1`–`Step_4`) & Literature Curation** | **Rémi KORDEK** | `report/Step_1.md`–`Step_4.md`, `README.md` problem statement & references |
| **Final Scientific Report (PDF)** | **Raphaël POUNGAVANON** | Synthesis of methodology, model comparison, regulatory backtesting, and limitations |
| **Oral Defense Presentation Slides** | **Rémi KORDEK** | Slide deck for project presentation and live walkthrough |
| **Repository Setup, Reproducibility & Environment** | **Raphaël POUNGAVANON** | Folder hierarchy, `.gitignore`, `.env.example`, pinned `requirements.txt` |
| **AI Governance (`CONTRIBUTIONS.md`, `PROMPT_LOG.md`, `AI_AUDIT.md`)** | **Both (Joint)** | Both members authored entries in `PROMPT_LOG.md` and `AI_AUDIT.md` |

---

## 3. Workload Summary & Verification

| Team Member | Git Author Handle(s) | Estimated Workload | Assigned Oral-Defense Modules |
| :--- | :--- | :---: | :--- |
| **Raphaël POUNGAVANON** | `Raphaël Pounga`, `Raphaël Poungavanon`, `bymonark` | **50%** | Module 1 (Data & EDA), Module 3 (ML Quantile Models), Final Report |
| **Rémi KORDEK** | `Remi2Vini` | **50%** | Module 2 (Baseline & Split), Module 4 (Backtesting & Reactivity), Defense Slides |

Both members reviewed each other's pull requests / branches (`Raphael`, `remi`, `master`) and jointly verified that all notebooks execute sequentially (`01` → `05`) without data leakage.
