<div align="center">

# ChurnUplift

### Customer churn prediction, T-Learner uplift modeling, SHAP explanations, and campaign ROI optimization.

[![Live App](https://img.shields.io/badge/Live_App-Streamlit_Cloud-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://churnuplift.streamlit.app/)
[![CI](https://img.shields.io/github/actions/workflow/status/princebehe/ChurnUplift/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/princebehe/ChurnUplift/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-T--Learner-059669?style=flat-square)](https://lightgbm.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipelines-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-7C3AED?style=flat-square)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://churnuplift.streamlit.app/)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?style=flat-square)](https://docs.astral.sh/ruff/)

**[Live Web App](https://churnuplift.streamlit.app/) · [GitHub Actions](https://github.com/princebehe/ChurnUplift/actions) · [Report an Issue](https://github.com/princebehe/ChurnUplift/issues)**

<a href="https://churnuplift.streamlit.app/"><img alt="Launch ChurnUplift" src="https://img.shields.io/badge/Launch%20ChurnUplift-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" height="40"></a>

<br /><br />

[Plain-English overview](#plain-english-overview) · [Observed results](#observed-results) · [Key features](#key-features) · [Architecture](#architecture) · [Quick start](#quick-start) · [Customer segments](#customer-segments) · [Project structure](#project-structure) · [FAQ](#faq)

</div>

<div align="center">

<br />

<img src="assets/dashboard.jpg" alt="ChurnUplift Streamlit dashboard showing Peak Net Profit, Incremental Saves, Baseline Churn AUC, and ROI curves" width="1100" />

</div>

---

## Plain-English Overview

Most churn models only answer one question: *"Who is likely to cancel?"*  
In practice, sending discounts to everyone likely to cancel wastes budget on **Lost Causes** (customers who leave anyway) and **Sure Things** (customers who would have stayed without a discount).

**ChurnUplift** answers the business question that actually drives profit: **"Who will stay *only because* we sent them a retention offer?"**

1. **Separates customers into 4 behavioral groups** — *Persuadables*, *Sure Things*, *Lost Causes*, and *Sleeping Dogs*.
2. **Simulates net dollar ROI** — Compares targeting by Uplift against Churn-Risk-only and Random targeting after subtracting offer costs.
3. **Explains every decision** — Uses SHAP values to show which customer behaviors (tenure, usage, support tickets, contract type) drive each score.

---

## Observed Results

On the default 4,000-customer simulation (`1,200`-customer held-out test split, `LTV = $240`, `Offer Cost = $35`):

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Baseline Churn ROC-AUC** | `0.752` | Control-group retention/churn discrimination |
| **Peak Net Profit (Uplift Model)** | `$31,376` | Achieved at top `60%` targeted (`236` incremental saves) |
| **Persuadable Segment** | `791` customers | `65.9%` of the held-out customer base |

---

## Key Features

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **A/B Data Generator** | `NumPy` + `Pandas` | Simulates randomized retention campaigns with heterogeneous treatment effects |
| **Preprocessing** | `scikit-learn` `ColumnTransformer` | Encodes categoricals (`OneHotEncoder`) and passes numeric features cleanly |
| **Uplift Engine** | `LightGBM` T-Learner | Trains separate control ($T=0$) and treated ($T=1$) retention models to estimate $\hat{\tau}(x)$ |
| **ROI & Profit Curves** | Custom evaluator | Computes incremental saves and net profit across targeting budgets ($5\%\text{–}100\%$) |
| **Explainability** | `SHAP` `TreeExplainer` | Ranks top positive and negative retention drivers per customer |
| **Web Studio** | `Streamlit` + `Altair` | Interactive LTV/cost simulator, segment scatter plot, CSV export, and SHAP inspector |

---

## Architecture

```mermaid
flowchart LR
    Data["A/B Subscription Data\n(data.py)"] --> Split["Stratified 70/30 Split\n(treatment=0 / 1)"]
    Split --> Ctrl["Control LightGBM\nP(retain | X, T=0)"]
    Split --> Trt["Treated LightGBM\nP(retain | X, T=1)"]
    Ctrl --> Uplift["Uplift Score\nP(T=1) - P(T=0)"]
    Trt --> Uplift
    Uplift --> ROI["Net Profit & Saves Curves\n(Uplift vs. Risk vs. Random)"]
    Trt --> SHAP["SHAP TreeExplainer\nPer-Customer Drivers"]
    ROI --> UI["Streamlit + Altair\napp.py"]
    SHAP --> UI
```

---

## Quick Start

### 1. Install

```powershell
git clone https://github.com/princebehe/ChurnUplift.git
cd ChurnUplift

python -m venv .venv
.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate

pip install -e ".[dev]"
```

### 2. Run linter and tests

```powershell
ruff check src tests app.py
pytest -v
```

### 3. Launch the Streamlit app

```powershell
streamlit run app.py
```

---

## Customer Segments

| Segment | Rule | Recommended Action |
| :--- | :--- | :--- |
| **Persuadable** | `uplift_score >= 0.08` | **Send retention offer** — highest incremental ROI |
| **Sure Thing** | `uplift_score < 0.08` and `p_retain_control >= 0.65` | **Do not disturb** — likely to stay without spending budget |
| **Lost Cause** | Low baseline retention and low uplift | **Skip offer** — unlikely to be saved by a discount |
| **Sleeping Dog** | `uplift_score <= -0.02` | **Do not disturb** — outreach correlates with lower retention |

---

## Project Structure

```text
ChurnUplift/
├── .github/workflows/
│   └── ci.yml                  # Automated ruff lint + pytest checks
├── .streamlit/
│   └── config.toml             # Dual light/dark dashboard theme
├── assets/
│   └── dashboard.jpg           # Live Streamlit dashboard screenshot
├── src/churn_uplift/
│   ├── __init__.py
│   ├── data.py                 # Synthetic A/B subscription dataset generator
│   └── model.py                # LightGBM T-Learner, ROI curves, and SHAP explainer
├── tests/
│   └── test_uplift.py          # Unit tests for uplift bounds, ROI, and SHAP
├── app.py                      # Streamlit + Altair interactive dashboard
├── pyproject.toml              # Package metadata, ruff & pytest config
└── requirements.txt            # Streamlit Community Cloud dependencies
```

---

## FAQ

<details>
<summary><strong>How is a T-Learner different from a standard churn model?</strong></summary>

A standard churn model only predicts $P(\text{churn} \mid X)$. A T-Learner fits two separate models—one on customers who received no offer ($T=0$) and one on customers who received an offer ($T=1$)—and estimates the **individual treatment effect** $\hat{\tau}(x) = \hat{P}(\text{retain} \mid X, T=1) - \hat{P}(\text{retain} \mid X, T=0)$.

</details>

<details>
<summary><strong>How is net campaign profit calculated?</strong></summary>

For each targeting threshold (top $5\%$ to $100\%$), the evaluator compares observed retention rates between treated and control customers inside that slice to estimate **incremental saves**, then computes:  
$\text{Net Profit} = (\text{Incremental Saves} \times \text{Customer LTV}) - (\text{Targeted Customers} \times \text{Offer Cost})$.

</details>
