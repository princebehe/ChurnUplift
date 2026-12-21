from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from churn_uplift.data import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


@dataclass
class UpliftBundle:
    control_model: Pipeline
    treated_model: Pipeline
    test_df: pd.DataFrame
    baseline_auc: float


def _build_pipeline(seed: int = 42) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
    clf = LGBMClassifier(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=23,
        random_state=seed,
        verbose=-1,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def train_t_learner(df: pd.DataFrame, seed: int = 42) -> UpliftBundle:
    """Train a T-Learner uplift model and score a held-out test split."""
    train_df, test_df = train_test_split(
        df, test_size=0.30, random_state=seed, stratify=df["treatment"]
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    ctrl_train = train_df[train_df["treatment"] == 0]
    trt_train = train_df[train_df["treatment"] == 1]

    control_model = _build_pipeline(seed=seed)
    treated_model = _build_pipeline(seed=seed + 1)

    control_model.fit(ctrl_train[ALL_FEATURES], ctrl_train["retained"])
    treated_model.fit(trt_train[ALL_FEATURES], trt_train["retained"])

    p_ctrl = control_model.predict_proba(test_df[ALL_FEATURES])[:, 1]
    p_trt = treated_model.predict_proba(test_df[ALL_FEATURES])[:, 1]

    scored = test_df.copy()
    scored["p_retain_control"] = np.round(p_ctrl, 4)
    scored["p_retain_treated"] = np.round(p_trt, 4)
    scored["churn_risk"] = np.round(1.0 - p_ctrl, 4)
    scored["uplift_score"] = np.round(p_trt - p_ctrl, 4)
    scored["segment"] = np.select(
        [
            scored["uplift_score"] >= 0.08,
            (scored["uplift_score"] < 0.08) & (scored["p_retain_control"] >= 0.65),
            scored["uplift_score"] <= -0.02,
        ],
        ["Persuadable", "Sure Thing", "Sleeping Dog"],
        default="Lost Cause",
    )

    ctrl_mask = scored["treatment"] == 0
    baseline_auc = float(
        roc_auc_score(1 - scored.loc[ctrl_mask, "retained"], scored.loc[ctrl_mask, "churn_risk"])
    )

    return UpliftBundle(
        control_model=control_model,
        treated_model=treated_model,
        test_df=scored,
        baseline_auc=round(baseline_auc, 3),
    )


def _cumulative_net_profit(
    sorted_df: pd.DataFrame,
    customer_ltv: float,
    offer_cost: float,
    strategy_name: str,
) -> pd.DataFrame:
    n_total = len(sorted_df)
    rows: list[dict[str, object]] = []

    for pct in range(5, 101, 5):
        k = max(1, int(n_total * (pct / 100.0)))
        top_k = sorted_df.iloc[:k]
        trt = top_k[top_k["treatment"] == 1]
        ctrl = top_k[top_k["treatment"] == 0]

        rate_trt = float(trt["retained"].mean()) if len(trt) > 0 else 0.0
        rate_ctrl = float(ctrl["retained"].mean()) if len(ctrl) > 0 else 0.0
        incremental_rate = rate_trt - rate_ctrl
        incremental_saves = incremental_rate * k
        net_profit = (incremental_saves * customer_ltv) - (k * offer_cost)

        rows.append(
            {
                "target_pct": pct,
                "targeted_customers": k,
                "incremental_saves": round(incremental_saves, 1),
                "net_profit": round(net_profit, 2),
                "strategy": strategy_name,
            }
        )

    return pd.DataFrame(rows)


def compute_qini_auuc(scored_df: pd.DataFrame) -> float:
    """Compute the normalized Qini coefficient (uplift area above random targeting)."""
    ordered = scored_df.sort_values("uplift_score", ascending=False).reset_index(drop=True)
    n = len(ordered)
    if n == 0:
        return 0.0

    cum_trt = ordered["treatment"].cumsum().to_numpy(dtype=float)
    cum_ctrl = (1 - ordered["treatment"]).cumsum().to_numpy(dtype=float)
    cum_y_trt = (ordered["treatment"] * ordered["retained"]).cumsum().to_numpy(dtype=float)
    cum_y_ctrl = ((1 - ordered["treatment"]) * ordered["retained"]).cumsum().to_numpy(dtype=float)

    valid = (cum_trt > 0) & (cum_ctrl > 0)
    gains = np.zeros(n, dtype=float)
    gains[valid] = cum_y_trt[valid] - cum_y_ctrl[valid] * (cum_trt[valid] / cum_ctrl[valid])

    total_gain = gains[-1]
    random_gains = np.linspace(0.0, total_gain, n)
    area_model = float(np.trapezoid(gains)) / n
    area_random = float(np.trapezoid(random_gains)) / n
    denom = abs(total_gain) if total_gain != 0 else 1.0
    return round((area_model - area_random) / denom, 4)


def compute_roi_curves(
    scored_df: pd.DataFrame,
    customer_ltv: float = 240.0,
    offer_cost: float = 35.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare campaign net profit across Uplift, Naive Churn Risk, and Random targeting."""
    by_uplift = scored_df.sort_values("uplift_score", ascending=False).reset_index(drop=True)
    by_risk = scored_df.sort_values("churn_risk", ascending=False).reset_index(drop=True)
    by_random = scored_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return pd.concat(
        [
            _cumulative_net_profit(by_uplift, customer_ltv, offer_cost, "Uplift Model"),
            _cumulative_net_profit(by_risk, customer_ltv, offer_cost, "Churn-Risk Only"),
            _cumulative_net_profit(by_random, customer_ltv, offer_cost, "Random Targeting"),
        ],
        ignore_index=True,
    )


def explain_customer(bundle: UpliftBundle, row_df: pd.DataFrame) -> pd.DataFrame:
    """Compute SHAP feature contributions for a single customer's retention prediction."""
    prep = bundle.treated_model.named_steps["prep"]
    clf = bundle.treated_model.named_steps["clf"]

    x_trans = prep.transform(row_df[ALL_FEATURES])
    feature_names = prep.get_feature_names_out()

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(x_trans)
    # Binary LightGBM returns list [class_0, class_1] or 2D array depending on shap version
    if isinstance(shap_values, list):
        vals = np.asarray(shap_values[1])[0]
    else:
        vals = np.asarray(shap_values)[0]

    clean_names = [name.split("__", maxsplit=1)[-1] for name in feature_names]
    out = pd.DataFrame({"feature": clean_names, "shap_impact": np.round(vals, 4)})
    return out.reindex(out["shap_impact"].abs().sort_values(ascending=False).index).head(10)
