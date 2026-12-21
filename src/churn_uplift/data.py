from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_spend",
    "support_tickets_90d",
    "usage_score",
    "autopay",
]
CATEGORICAL_FEATURES = ["contract_type", "plan_tier"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def generate_uplift_dataset(n_samples: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic subscription dataset with heterogeneous retention uplift.

    Includes four behavioral archetypes:
    - Persuadables: medium-tenure, price-sensitive, high support tickets -> strong positive uplift
    - Sure Things: long-tenure, autopay, high usage -> stay regardless
    - Lost Causes: very low usage + month-to-month -> churn regardless
    - Sleeping Dogs: low-ticket, stable users who react negatively to promo outreach
    """
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 60, size=n_samples)
    monthly_spend = np.round(rng.uniform(25.0, 140.0, size=n_samples), 2)
    support_tickets_90d = rng.poisson(1.4, size=n_samples)
    usage_score = np.round(np.clip(rng.normal(62.0, 20.0, size=n_samples), 5.0, 100.0), 1)
    autopay = rng.binomial(1, 0.58, size=n_samples)
    contract_type = rng.choice(["Month-to-Month", "One-Year", "Two-Year"], size=n_samples, p=[0.55, 0.25, 0.20])
    plan_tier = rng.choice(["Basic", "Standard", "Pro"], size=n_samples, p=[0.40, 0.40, 0.20])

    # Randomized 50/50 retention offer assignment (A/B campaign)
    treatment = rng.binomial(1, 0.50, size=n_samples)

    # Baseline log-odds of retaining WITHOUT an offer
    contract_bonus = np.where(contract_type == "Two-Year", 1.3, np.where(contract_type == "One-Year", 0.6, -0.5))
    baseline_logit = (
        -0.4
        + 0.035 * tenure_months
        + 0.03 * (usage_score - 50.0)
        - 0.35 * support_tickets_90d
        + 0.55 * autopay
        - 0.012 * (monthly_spend - 60.0)
        + contract_bonus
    )

    # Heterogeneous treatment effect (true uplift in log-odds)
    # Strongest for month-to-month, price-sensitive, mid-usage customers with 1-3 tickets
    persuadable_signal = (
        1.6 * (contract_type == "Month-to-Month").astype(float)
        + 0.015 * np.maximum(monthly_spend - 55.0, 0.0)
        + 0.35 * ((support_tickets_90d >= 1) & (support_tickets_90d <= 3)).astype(float)
        - 0.02 * np.maximum(tenure_months - 24, 0)
        - 0.65 * (usage_score > 80.0).astype(float)  # Sleeping-dog nudge effect
    )

    logit = baseline_logit + treatment * persuadable_signal
    retain_prob = 1.0 / (1.0 + np.exp(-logit))
    retained = rng.binomial(1, retain_prob)

    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{10000 + i}" for i in range(n_samples)],
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend,
            "support_tickets_90d": support_tickets_90d,
            "usage_score": usage_score,
            "autopay": autopay,
            "contract_type": contract_type,
            "plan_tier": plan_tier,
            "treatment": treatment,
            "retained": retained,
        }
    )
