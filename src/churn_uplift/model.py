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

from churn_uplift.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@dataclass
class UpliftBundle:
    control_model: Pipeline
    treated_model: Pipeline
    test_df: pd.DataFrame
    baseline_auc: float
    feature_cols: list[str]


def _build_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    seed: int = 42,
) -> Pipeline:
    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_features:
        transformers.append(("num", "passthrough", numeric_features))
    if categorical_features:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
        )
    preprocessor = ColumnTransformer(transformers=transformers)
    clf = LGBMClassifier(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=23,
        random_state=seed,
        verbose=-1,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def prepare_custom_dataframe(
    raw_df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    id_col: str | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Normalize an uploaded CSV into the standard schema and detect feature types."""
    if treatment_col == outcome_col:
        raise ValueError("Treatment and outcome columns must be different.")

    df = raw_df.dropna(subset=[treatment_col, outcome_col]).copy()
    if len(df) < 40:
        raise ValueError("Uploaded CSV must have at least 40 valid rows.")

    for col_name in (treatment_col, outcome_col):
        unique_vals = set(df[col_name].dropna().unique())
        if not unique_vals.issubset({0, 1}):
            raise ValueError(f"Column '{col_name}' must contain binary 0/1 values.")

    if id_col and id_col in df.columns:
        df["customer_id"] = df[id_col].astype(str)
    else:
        df["customer_id"] = [f"ROW-{i + 1}" for i in range(len(df))]

    df["treatment"] = df[treatment_col].astype(int)
    df["retained"] = df[outcome_col].astype(int)

    if df["treatment"].nunique() < 2 or df["retained"].nunique() < 2:
        raise ValueError("Both treatment (0/1) and outcome (0/1) must contain both classes.")

    excluded = {"customer_id", "treatment", "retained", treatment_col, outcome_col}
    if id_col:
        excluded.add(id_col)

    candidate_cols = [c for c in df.columns if c not in excluded]
    if not candidate_cols:
        raise ValueError("CSV must contain at least one feature column.")

    numeric_features: list[str] = []
    categorical_features: list[str] = []
    for col in candidate_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
            numeric_features.append(col)
        else:
            df[col] = df[col].fillna("Missing").astype(str)
            categorical_features.append(col)

    return df, numeric_features, categorical_features


def train_t_learner(
    df: pd.DataFrame,
    seed: int = 42,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> UpliftBundle:
    """Train a T-Learner uplift model and score a held-out test split."""
    num_cols = NUMERIC_FEATURES if numeric_features is None else numeric_features
    cat_cols = CATEGORICAL_FEATURES if categorical_features is None else categorical_features
    feature_cols = num_cols + cat_cols

    train_df, test_df = train_test_split(
        df, test_size=0.30, random_state=seed, stratify=df["treatment"]
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    ctrl_train = train_df[train_df["treatment"] == 0]
    trt_train = train_df[train_df["treatment"] == 1]

    control_model = _build_pipeline(num_cols, cat_cols, seed=seed)
    treated_model = _build_pipeline(num_cols, cat_cols, seed=seed + 1)

    control_model.fit(ctrl_train[feature_cols], ctrl_train["retained"])
    treated_model.fit(trt_train[feature_cols], trt_train["retained"])

    p_ctrl = control_model.predict_proba(test_df[feature_cols])[:, 1]
    p_trt = treated_model.predict_proba(test_df[feature_cols])[:, 1]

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
        feature_cols=feature_cols,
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

    x_trans = prep.transform(row_df[bundle.feature_cols])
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
