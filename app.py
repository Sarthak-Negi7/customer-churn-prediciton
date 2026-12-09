import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent  # works no matter where you run it from
DATA_CANDIDATES = [
    BASE / "data" / "telco_churn.csv",
    Path(r"E:\archive(5)\WA_Fn-UseC_-Telco-Customer-Churn.csv"),
    BASE / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.exists()), None)
MODELS = BASE / "models"
RESULTS = BASE / "results"
CM_DIR = RESULTS / "confusion_matrices"

ACCENT, RED, GREEN, AMBER = "#6C63FF", "#FF5C5C", "#2ECC9A", "#FFB347"

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#6C63FF 0%,#3FA9F5 100%);
       padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;}
.hero h1 {color: white; margin: 0; font-size: 2rem; padding: 0;}
.hero p {color: rgba(255,255,255,.88); margin: .35rem 0 0 0;}
div[data-testid="stMetric"] {background: rgba(128,128,160,.12);
       border: 1px solid rgba(128,128,160,.28); padding: 1rem 1.2rem; border-radius: 14px;}
.stTabs [data-baseweb="tab-list"] {gap: 8px;}
.stTabs [data-baseweb="tab"] {padding: 8px 18px;}
.risk {padding: 1.2rem 1.5rem; border-radius: 14px; color: white; margin-bottom: .8rem;}
.risk h2 {margin: 0; color: white; padding: 0;}
.risk span {opacity: .9;}
.tip {background: rgba(128,128,160,.12); border-left: 4px solid #6C63FF;
      padding: .6rem .9rem; border-radius: 8px; margin-bottom: .5rem;}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="hero"><h1>📉 Customer Churn Prediction</h1>'
    '<p>Comparative study of machine learning algorithms on the Telco customer dataset</p></div>',
    unsafe_allow_html=True,
)

if DATA_PATH is None:
    st.error("CSV not found. Put it at data/telco_churn.csv or next to app.py.")
    st.stop()

# On a fresh server (e.g. Streamlit Cloud) the model files don't exist yet: train once.
if not (MODELS / "best_model.joblib").exists() or not (MODELS / "model_metrics.csv").exists():
    with st.spinner("First start: training the models (about a minute)..."):
        try:
            from train import main as train_models
            train_models(DATA_PATH)
        except Exception as e:
            st.error(f"Training failed: {e}")


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


@st.cache_resource
def load_model():
    return joblib.load(MODELS / "best_model.joblib")


def rate_chart(frame, col, order=None, horizontal=False):
    """Bar chart of churn rate (%) per group; the highest bar is red."""
    g = frame.groupby(col, observed=True)["churn_flag"].mean().reset_index()
    g.columns = ["group", "rate"]
    g["group"] = g["group"].astype(str)
    top = float(g["rate"].max())
    dom = alt.Scale(domain=[0, min(100, top * 1.25)])
    color = alt.condition(alt.datum.rate == top, alt.value(RED), alt.value(ACCENT))
    tip = [alt.Tooltip("group:N", title="Group"), alt.Tooltip("rate:Q", format=".1f", title="Churn %")]
    if horizontal:
        base = alt.Chart(g).encode(
            y=alt.Y("group:N", sort=order or "-x", title=None),
            x=alt.X("rate:Q", title="Churn rate (%)", scale=dom), tooltip=tip)
        bars = base.mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6).encode(color=color)
        text = base.mark_text(align="left", dx=6, color="#9aa0ff").encode(
            text=alt.Text("rate:Q", format=".1f"))
    else:
        base = alt.Chart(g).encode(
            x=alt.X("group:N", sort=order or "-y", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("rate:Q", title="Churn rate (%)", scale=dom), tooltip=tip)
        bars = base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(color=color)
        text = base.mark_text(dy=-8, color="#9aa0ff").encode(text=alt.Text("rate:Q", format=".1f"))
    return (bars + text).properties(height=280)


df = load_data()
tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🔮 Predict", "🏆 Model Comparison"])

# ---------------- Dashboard ----------------
with tab1:
    churned = int((df["Churn"] == "Yes").sum())
    active = len(df) - churned
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{len(df):,}")
    c2.metric("Active", f"{active:,}")
    c3.metric("Churned", f"{churned:,}")
    c4.metric("Churn rate", f"{churned / len(df):.1%}")

    d = df.assign(churn_flag=(df["Churn"] == "Yes").astype(int) * 100)
    d["Tenure"] = pd.cut(d["tenure"], [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
    d["Monthly"] = pd.cut(d["MonthlyCharges"], [0, 35, 70, 105, 200], labels=["<35", "35-70", "70-105", "105+"])

    st.write("")
    a, b = st.columns(2)
    with a:
        st.markdown("#### Customer split")
        split = pd.DataFrame({"Status": ["Active", "Churned"], "Customers": [active, churned]})
        donut = alt.Chart(split).mark_arc(innerRadius=70).encode(
            theta="Customers:Q",
            color=alt.Color("Status:N", scale=alt.Scale(domain=["Active", "Churned"], range=[GREEN, RED]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Status:N", "Customers:Q"],
        ).properties(height=280)
        st.altair_chart(donut)
    with b:
        st.markdown("#### Churn rate by contract")
        st.altair_chart(rate_chart(d, "Contract", ["Month-to-month", "One year", "Two year"]))

    a, b = st.columns(2)
    with a:
        st.markdown("#### Churn rate by internet service")
        st.altair_chart(rate_chart(d, "InternetService"))
    with b:
        st.markdown("#### Churn rate by tenure (months)")
        st.altair_chart(rate_chart(d, "Tenure", ["0-12", "13-24", "25-48", "49-72"]))

    a, b = st.columns(2)
    with a:
        st.markdown("#### Churn rate by monthly charges ($)")
        st.altair_chart(rate_chart(d, "Monthly", ["<35", "35-70", "70-105", "105+"]))
    with b:
        st.markdown("#### Churn rate by payment method")
        st.altair_chart(rate_chart(d, "PaymentMethod", horizontal=True))

# ---------------- Predict ----------------
with tab2:
    if not (MODELS / "best_model.joblib").exists():
        st.warning("Run train.py first to create the model.")
    else:
        model = load_model()
        X_ref = df.drop(columns=["customerID", "Churn"])
        num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

        mode = st.radio("Customer input", ["New customer", "Existing customer"], horizontal=True)
        if mode == "Existing customer":
            cid = st.selectbox("Customer ID", df["customerID"])
            defaults = X_ref.loc[df["customerID"] == cid].iloc[0]
        else:
            defaults = X_ref.mode().iloc[0]

        groups = {
            "👤 Demographics": ["gender", "SeniorCitizen", "Partner", "Dependents"],
            "💳 Account & billing": ["tenure", "Contract", "PaperlessBilling", "PaymentMethod",
                                     "MonthlyCharges", "TotalCharges"],
            "📡 Services": ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
                            "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
                            "StreamingMovies"],
        }

        values = {}
        with st.form("predict_form"):
            for title, cols_in_group in groups.items():
                st.markdown(f"**{title}**")
                cols = st.columns(3)
                for i, c in enumerate(cols_in_group):
                    with cols[i % 3]:
                        if c in num_cols:
                            default = pd.to_numeric(defaults[c], errors="coerce")
                            default = float(X_ref[c].median()) if pd.isna(default) else float(default)
                            values[c] = st.number_input(c, min_value=0.0, value=default)
                        else:
                            opts = sorted(X_ref[c].unique().tolist())
                            values[c] = st.selectbox(c, opts, index=opts.index(defaults[c]))
            submitted = st.form_submit_button("Predict churn risk")

        if submitted:
            prob = float(model.predict_proba(pd.DataFrame([values]))[0, 1])
            risk, color = (("Low", GREEN) if prob < 0.33 else ("Medium", AMBER) if prob < 0.66 else ("High", RED))
            r1, r2 = st.columns([1, 1])
            with r1:
                st.markdown(
                    f'<div class="risk" style="background:{color}"><span>Churn probability</span>'
                    f'<h2>{prob:.1%}</h2><span>Risk level: <b>{risk}</b></span></div>',
                    unsafe_allow_html=True)
                st.progress(min(max(prob, 0.0), 1.0))
            with r2:
                tips = []
                if values["Contract"] == "Month-to-month":
                    tips.append("Offer a discount for moving to a 1- or 2-year contract.")
                if values["InternetService"] == "Fiber optic":
                    tips.append("Check service quality and pricing for fiber customers.")
                if values["TechSupport"] == "No":
                    tips.append("Offer free or discounted tech support.")
                if values["OnlineSecurity"] == "No":
                    tips.append("Bundle online security as a free trial.")
                if values["tenure"] < 12:
                    tips.append("New customer: run an onboarding / early-engagement campaign.")
                if values["PaymentMethod"] == "Electronic check":
                    tips.append("Encourage auto-pay with a small incentive.")
                st.markdown("**Retention tips**")
                if risk == "Low":
                    st.success("Customer looks stable. Keep monitoring.")
                elif tips:
                    for t in tips:
                        st.markdown(f'<div class="tip">{t}</div>', unsafe_allow_html=True)
                else:
                    st.info("No specific risk factors found. Consider a loyalty reward.")

# ---------------- Model comparison ----------------
with tab3:
    if not (MODELS / "model_metrics.csv").exists():
        st.warning("Run train.py first to create the metrics.")
    else:
        metrics = pd.read_csv(MODELS / "model_metrics.csv")
        meta = json.load(open(MODELS / "model_metadata.json"))
        best = meta["best_model"]
        st.success(f"🏆 Best model (highest 5-fold CV F1): **{best}**")

        score_cols = ["CV F1", "Accuracy", "Precision", "Recall", "F1"]
        try:
            st.dataframe(metrics.style.highlight_max(subset=score_cols, color="#2e7d5b")
                         .format({c: "{:.4f}" for c in score_cols}), hide_index=True)
        except Exception:
            st.dataframe(metrics)

        st.markdown("#### Test-set metrics")
        long = metrics.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1"],
                            var_name="Metric", value_name="Score")
        chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="Metric:N",
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Metric:N", scale=alt.Scale(
                range=[ACCENT, "#3FA9F5", GREEN, AMBER]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Model:N", "Metric:N", alt.Tooltip("Score:Q", format=".3f")],
        ).properties(height=340)
        st.altair_chart(chart)

        st.markdown("#### Confusion matrices")
        imgs = sorted(CM_DIR.glob("*.png"))
        if imgs:
            for col, img in zip(st.columns(len(imgs)), imgs):
                col.image(str(img), caption=img.stem.replace("_", " "))
