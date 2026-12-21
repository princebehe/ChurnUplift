from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from churn_uplift.data import generate_uplift_dataset
from churn_uplift.model import (
    UpliftBundle,
    compute_qini_auuc,
    compute_roi_curves,
    explain_customer,
    train_t_learner,
)

st.set_page_config(
    page_title="ChurnUplift — Retention ROI & Uplift Engine",
    page_icon=":material/trending_up:",
    layout="wide",
)


@st.cache_resource
def get_trained_bundle(n_samples: int) -> UpliftBundle:
    """Generate dataset and fit T-Learner LightGBM uplift models."""
    df = generate_uplift_dataset(n_samples=n_samples, seed=42)
    return train_t_learner(df, seed=42)


with st.sidebar:
    st.markdown("## :material/trending_up: ChurnUplift")
    st.caption("Target persuadable customers, not just high churn risk.")

    n_samples = st.select_slider(
        "Simulation dataset size",
        options=[2000, 4000, 6000],
        value=4000,
    )
    customer_ltv = st.number_input(
        "Saved customer LTV ($)",
        min_value=50.0,
        max_value=2000.0,
        value=240.0,
        step=20.0,
    )
    offer_cost = st.number_input(
        "Retention offer cost ($)",
        min_value=5.0,
        max_value=300.0,
        value=35.0,
        step=5.0,
    )

bundle = get_trained_bundle(n_samples)
scored_df = bundle.test_df
roi_df = compute_roi_curves(scored_df, customer_ltv=customer_ltv, offer_cost=offer_cost)
qini_score = compute_qini_auuc(scored_df)

uplift_rows = roi_df[roi_df["strategy"] == "Uplift Model"]
best_row = uplift_rows.loc[uplift_rows["net_profit"].idxmax()]
persuadable_count = int((scored_df["segment"] == "Persuadable").sum())

st.title(":material/trending_up: Customer churn & uplift modeling engine")
st.markdown(
    f":blue-badge[LightGBM T-Learner] &nbsp; "
    f":green-badge[Test Split: {len(scored_df):,} customers] &nbsp; "
    f":violet-badge[Baseline Churn AUC: {bundle.baseline_auc:.3f}] &nbsp; "
    f":orange-badge[Qini Score: {qini_score:+.3f}]"
)

with st.grid(4, gap="medium"):
    st.metric(
        "Peak net profit",
        f"${best_row['net_profit']:,.0f}",
        delta=f"At top {int(best_row['target_pct'])}% targeted",
        border=True,
        height="stretch",
    )
    st.metric(
        "Incremental saves",
        f"{best_row['incremental_saves']:.0f}",
        delta="customers retained",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Persuadable segment",
        f"{persuadable_count:,}",
        delta=f"{persuadable_count / len(scored_df) * 100:.1f}% of base",
        border=True,
        height="stretch",
    )
    st.metric(
        "Baseline churn AUC",
        f"{bundle.baseline_auc:.3f}",
        border=True,
        height="stretch",
    )

view = st.segmented_control(
    "View",
    options=["ROI & profit curves", "Customer segments", "SHAP customer inspector"],
    default="ROI & profit curves",
    label_visibility="collapsed",
    key="uplift_view",
)

if view == "ROI & profit curves":
    c1, c2 = st.columns([3, 2])
    with c1, st.container(border=True):
        st.subheader("Net campaign profit by targeting strategy")
        profit_chart = (
            alt.Chart(roi_df)
            .mark_line(point=True)
            .encode(
                x=alt.X("target_pct:Q", title="% of customers targeted"),
                y=alt.Y("net_profit:Q", title="Net profit ($)"),
                color=alt.Color(
                    "strategy:N",
                    title="Targeting strategy",
                    legend=alt.Legend(orient="bottom"),
                ),
                tooltip=[
                    alt.Tooltip("strategy:N", title="Strategy"),
                    alt.Tooltip("target_pct:Q", title="Targeted (%)"),
                    alt.Tooltip("incremental_saves:Q", title="Incremental saves", format=".1f"),
                    alt.Tooltip("net_profit:Q", title="Net profit ($)", format="$,.0f"),
                ],
            )
        )
        st.altair_chart(profit_chart, alt="Net profit comparison across targeting strategies")

    with c2, st.container(border=True):
        st.subheader("Incremental saves curve")
        saves_chart = (
            alt.Chart(roi_df)
            .mark_line()
            .encode(
                x=alt.X("target_pct:Q", title="% of customers targeted"),
                y=alt.Y("incremental_saves:Q", title="Incremental retained customers"),
                color=alt.Color(
                    "strategy:N",
                    title="Strategy",
                    legend=alt.Legend(orient="bottom"),
                ),
                tooltip=["strategy:N", "target_pct:Q", "incremental_saves:Q"],
            )
        )
        st.altair_chart(saves_chart, alt="Incremental retained customers by strategy")

elif view == "Customer segments":
    seg_summary = (
        scored_df.groupby("segment", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_churn_risk=("churn_risk", "mean"),
            avg_uplift=("uplift_score", "mean"),
            avg_spend=("monthly_spend", "mean"),
        )
        .sort_values("avg_uplift", ascending=False)
    )

    c1, c2 = st.columns([2, 3])
    with c1, st.container(border=True):
        st.subheader("Behavioral quadrants")
        st.dataframe(
            seg_summary,
            hide_index=True,
            alt="Summary of customer uplift segments",
            column_config={
                "segment": st.column_config.TextColumn("Segment"),
                "customers": st.column_config.NumberColumn("Customers", format="%d"),
                "avg_churn_risk": st.column_config.ProgressColumn(
                    "Avg churn risk", min_value=0, max_value=1, format="%.2f"
                ),
                "avg_uplift": st.column_config.NumberColumn("Avg uplift", format="%+.3f"),
                "avg_spend": st.column_config.NumberColumn("Avg spend", format="$%.0f"),
            },
        )

    with c2, st.container(border=True):
        st.subheader("Churn risk vs. uplift score")
        scatter = (
            alt.Chart(scored_df.sample(min(600, len(scored_df)), random_state=42))
            .mark_circle(size=55, opacity=0.7)
            .encode(
                x=alt.X("churn_risk:Q", title="Baseline churn risk"),
                y=alt.Y("uplift_score:Q", title="Predicted uplift (retention gain)"),
                color=alt.Color("segment:N", title="Segment"),
                tooltip=["customer_id:N", "segment:N", "churn_risk:Q", "uplift_score:Q", "monthly_spend:Q"],
            )
        )
        st.altair_chart(scatter, alt="Scatter plot of churn risk versus predicted uplift")

    with st.container(border=True):
        st.subheader("Top persuadable customers to target")
        top_targets = scored_df.sort_values("uplift_score", ascending=False).head(50)
        st.dataframe(
            top_targets[
                [
                    "customer_id",
                    "segment",
                    "uplift_score",
                    "churn_risk",
                    "monthly_spend",
                    "tenure_months",
                    "contract_type",
                ]
            ],
            hide_index=True,
            alt="Top 50 persuadable customers ranked by uplift score",
        )
        st.download_button(
            "Download target list (CSV)",
            data=top_targets.to_csv(index=False),
            file_name="persuadable_targets.csv",
            mime="text/csv",
            icon=":material/download:",
        )

elif view == "SHAP customer inspector":
    selected_id = st.selectbox(
        "Select customer ID",
        options=scored_df.sort_values("uplift_score", ascending=False)["customer_id"].tolist()[:100],
    )
    cust_row = scored_df[scored_df["customer_id"] == selected_id].iloc[[0]]
    cust = cust_row.iloc[0]

    with st.grid(4, gap="medium"):
        st.metric("Segment", str(cust["segment"]), border=True, height="stretch")
        st.metric("Uplift score", f"{cust['uplift_score']:+.3f}", border=True, height="stretch")
        st.metric("Baseline churn risk", f"{cust['churn_risk']:.1%}", border=True, height="stretch")
        action = "Send retention offer" if cust["uplift_score"] >= 0.05 else "Do not disturb"
        st.metric("Recommended action", action, border=True, height="stretch")

    shap_df = explain_customer(bundle, cust_row)
    with st.container(border=True):
        st.subheader(f"Top SHAP drivers for {selected_id}")
        shap_chart = (
            alt.Chart(shap_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("shap_impact:Q", title="SHAP impact on retention log-odds"),
                y=alt.Y("feature:N", title="Feature", sort="-x"),
                color=alt.condition(
                    alt.datum.shap_impact > 0,
                    alt.value("#059669"),
                    alt.value("#DC2626"),
                ),
                tooltip=["feature:N", "shap_impact:Q"],
            )
        )
        st.altair_chart(shap_chart, alt=f"SHAP feature impacts for {selected_id}")
