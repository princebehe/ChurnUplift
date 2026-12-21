from __future__ import annotations

from churn_uplift.data import generate_uplift_dataset
from churn_uplift.model import (
    compute_qini_auuc,
    compute_roi_curves,
    explain_customer,
    train_t_learner,
)


def test_t_learner_uplift_and_auc() -> None:
    df = generate_uplift_dataset(n_samples=1500, seed=42)
    bundle = train_t_learner(df, seed=42)

    assert 0.60 <= bundle.baseline_auc <= 1.0
    assert (bundle.test_df["uplift_score"] >= -1.0).all()
    assert (bundle.test_df["uplift_score"] <= 1.0).all()
    assert set(bundle.test_df["segment"]).issubset(
        {"Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog"}
    )


def test_roi_curves_and_shap_explanation() -> None:
    df = generate_uplift_dataset(n_samples=1500, seed=7)
    bundle = train_t_learner(df, seed=7)

    roi_df = compute_roi_curves(bundle.test_df, customer_ltv=240.0, offer_cost=35.0)
    uplift_peak = roi_df[roi_df["strategy"] == "Uplift Model"]["net_profit"].max()
    assert uplift_peak > 0.0
    assert compute_qini_auuc(bundle.test_df) > 0.0

    shap_df = explain_customer(bundle, bundle.test_df.iloc[[0]])
    assert not shap_df.empty
    assert {"feature", "shap_impact"}.issubset(shap_df.columns)
