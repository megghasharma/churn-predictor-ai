"""
Customer Churn Prediction Dashboard
===================================
Streamlit app for exploring the synthetic customer data, scoring a single
customer with the trained model, and generating retention suggestions.

Run from the repository root: streamlit run src/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ai_insights import generate_ai_insights  # noqa: E402
from features import REGIONS, engineer  # noqa: E402

# Page config
st.set_page_config(page_title="Churn Predictor AI", page_icon="📊", layout="wide")

# Load artifacts
@st.cache_resource
def load_model():
    base = Path(__file__).parent / "artifacts"
    if not base.exists():
        base = Path("src/artifacts")
    # model.pkl is a fitted scikit-learn estimator (a scaler + model pipeline
    # for logistic regression); it takes the raw feature columns.
    with open(base / "model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(base / "features.json") as f:
        features = json.load(f)
    with open(base / "metrics.json") as f:
        metrics = json.load(f)
    with open(base / "model_info.json") as f:
        info = json.load(f)
    return model, features, metrics, info

@st.cache_data
def load_data():
    for p in ["data/customers.csv", "../data/customers.csv"]:
        if Path(p).exists():
            return pd.read_csv(p)
    return None

model, feature_cols, metrics, model_info = load_model()
df = load_data()

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Dashboard Overview", "Individual Prediction", "AI Retention Insights", "Model Performance"])

# Page 1: dashboard overview
if page == "Dashboard Overview":
    st.title("Customer Churn Analytics Dashboard")
    st.markdown("Churn patterns in a synthetic dataset of 2,500 UK car rental customers. "
                "No real customer data is used.")

    if df is not None:
        churned = df["churned"].sum()
        total = len(df)
        rate = churned / total

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Customers", f"{total:,}")
        c2.metric("Churned", f"{churned:,}", delta=f"{rate:.1%}", delta_color="inverse")
        c3.metric("Retained", f"{total - churned:,}")
        c4.metric("Avg Tenure", f"{df['tenure_months'].mean():.1f} months")

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Churn Rate by Region")
            region_churn = df.groupby("region")["churned"].mean().sort_values(ascending=True).reset_index()
            region_churn.columns = ["Region", "Churn Rate"]
            fig = px.bar(region_churn, x="Churn Rate", y="Region", orientation="h",
                         color="Churn Rate", color_continuous_scale="RdYlGn_r")
            fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")

        with col2:
            st.subheader("Churn by Age Group")
            df["age_group"] = pd.cut(df["age"], bins=[17, 25, 35, 50, 66],
                                     labels=["18-25", "26-35", "36-50", "51-65"])
            age_churn = df.groupby("age_group")["churned"].mean().reset_index()
            age_churn.columns = ["Age Group", "Churn Rate"]
            fig2 = px.bar(age_churn, x="Age Group", y="Churn Rate",
                          color="Churn Rate", color_continuous_scale="RdYlGn_r")
            fig2.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig2, width="stretch")

        col3, col4 = st.columns(2)

        with col3:
            st.subheader("Digital Engagement vs Churn")
            fig3 = px.histogram(df, x="digital_engagement_score", color="churned",
                                barmode="overlay", nbins=30,
                                labels={"churned": "Churned", "digital_engagement_score": "Digital Engagement"},
                                color_discrete_map={0: "#2ecc71", 1: "#e74c3c"})
            fig3.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig3, width="stretch")

        with col4:
            st.subheader("Satisfaction vs Churn")
            sat_df = df.groupby(["pricing_satisfaction", "churned"]).size().reset_index(name="count")
            fig4 = px.bar(sat_df, x="pricing_satisfaction", y="count", color="churned",
                          barmode="group", labels={"pricing_satisfaction": "Pricing Satisfaction (1-10)"},
                          color_discrete_map={0: "#2ecc71", 1: "#e74c3c"})
            fig4.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig4, width="stretch")


# Page 2: individual prediction
elif page == "Individual Prediction":
    st.title("Individual Churn Prediction")
    st.markdown("Enter customer details to predict their churn risk.")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", 18, 65, 30)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            tenure = st.number_input("Tenure (months)", 1, 120, 12)
            spend = st.number_input("Monthly Spend (£)", 10.0, 1000.0, 80.0)
        with col2:
            rentals = st.number_input("Rentals (12 months)", 0, 50, 6)
            digital = st.slider("Digital Engagement", 0.0, 1.0, 0.3, 0.01)
            price_sat = st.slider("Pricing Satisfaction", 1, 10, 6)
            svc_sat = st.slider("Service Satisfaction", 1, 10, 7)
        with col3:
            nps = st.slider("NPS Score", -100, 100, 20)
            loyal = st.selectbox("Loyalty Member", ["Yes", "No"])
            complaints = st.number_input("Complaints (6 months)", 0, 10, 0)
            region = st.selectbox("Region", REGIONS)

        submitted = st.form_submit_button("Predict Churn Risk", width="stretch")

    if submitted:
        profile = {
            "age": age, "gender": gender, "tenure_months": tenure,
            "monthly_spend_gbp": spend, "num_rentals_12m": rentals,
            "digital_engagement_score": digital, "pricing_satisfaction": price_sat,
            "service_satisfaction": svc_sat, "nps_score": nps,
            "loyalty_member": 1 if loyal == "Yes" else 0,
            "complaints_last_6m": complaints, "region": region,
        }
        # Same feature engineering as training (src/features.py)
        X_input = engineer(pd.DataFrame([profile]))[feature_cols]
        prob = model.predict_proba(X_input)[0][1]

        st.markdown("---")
        risk = "🔴 HIGH" if prob > 0.7 else "🟡 MEDIUM" if prob > 0.4 else "🟢 LOW"

        rc1, rc2 = st.columns([1, 2])
        with rc1:
            st.metric("Churn Probability", f"{prob:.1%}")
            st.metric("Risk Level", risk)
        with rc2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                title={"text": "Churn Risk Score"},
                gauge={"axis": {"range": [0, 100]},
                       "bar": {"color": "#e74c3c" if prob > 0.7 else "#f39c12" if prob > 0.4 else "#2ecc71"},
                       "steps": [
                           {"range": [0, 40], "color": "#d5f5e3"},
                           {"range": [40, 70], "color": "#fdebd0"},
                           {"range": [70, 100], "color": "#fadbd8"}]}))
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, width="stretch")

        # Store in session for AI insights page
        st.session_state["last_profile"] = profile
        st.session_state["last_prob"] = prob


# Page 3: AI retention insights
elif page == "AI Retention Insights":
    st.title("Retention Insights")
    st.markdown("Retention suggestions for the customer scored on the **Individual Prediction** page. "
                "With `ANTHROPIC_API_KEY` set they come from Claude; otherwise from simple rules. "
                "Figures quoted are churn rates in the synthetic training data: they show which customers "
                "churn more, not what an action would change.")

    if "last_profile" not in st.session_state:
        st.info("Go to **Individual Prediction** first to generate a customer profile, then return here for AI recommendations.")
    else:
        profile = st.session_state["last_profile"]
        prob = st.session_state["last_prob"]

        st.markdown(f"**Customer Profile:** Age {profile['age']}, {profile['region']}, "
                    f"Tenure {profile['tenure_months']}m, Churn Prob: {prob:.1%}")

        if st.button("Generate AI Insights", width="stretch"):
            with st.spinner("Generating personalised retention strategy..."):
                insights = generate_ai_insights(profile, prob)

            if insights.get("error"):
                st.warning(insights["error"])
            st.caption("Source: " + ("Claude API" if insights["source"] == "claude" else "rule-based fallback"))

            st.subheader("Risk Summary")
            st.write(insights["risk_summary"])

            st.subheader("Retention Suggestions")
            for i, rec in enumerate(insights["recommendations"], 1):
                with st.expander(f"Suggestion {i}: {rec['action']}", expanded=True):
                    st.write(f"**Rationale:** {rec['rationale']}")


# Page 4: model performance
elif page == "Model Performance":
    st.title("Model Performance Comparison")
    selected = model_info["selected_model"]
    st.markdown(f"Deployed model: **{selected}**, chosen by {model_info['selected_by']}. "
                "Test figures are on a held-out 20% of customers (500, of whom 86 churned).")

    for name, m in metrics.items():
        label = f"**{name}**: test ROC-AUC {m['roc_auc']:.4f}" + (" (deployed)" if name == selected else "")
        with st.expander(label, expanded=(name == selected)):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test ROC-AUC", f"{m['roc_auc']:.4f}")
            c2.metric("Test PR-AUC", f"{m['pr_auc']:.4f}")
            c3.metric("CV ROC-AUC", f"{m['cv_mean']:.4f} ± {m['cv_std']:.4f}")
            c4.metric("Churners in top 20% by risk", f"{m['top20_capture']:.1%}")

            if "report" in m:
                st.markdown("**Classification Report:**")
                report_df = pd.DataFrame(m["report"]).T
                st.dataframe(report_df.round(3), width="stretch")

            if "confusion" in m:
                cm = np.array(m["confusion"])
                fig = px.imshow(cm, text_auto=True, labels=dict(x="Predicted", y="Actual"),
                                x=["Retained", "Churned"], y=["Retained", "Churned"],
                                color_continuous_scale="Blues")
                fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig, width="stretch")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("Built by **Megha Sharma**")
st.sidebar.markdown("MSc Management (Business Analytics), Swansea University")
