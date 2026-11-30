import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="Banking Customer Churn Analytics", page_icon="🏦", layout="wide")
st.title("🏦 Banking Customer Segmentation & Churn Analytics")
st.caption("Interactive demonstration dashboard built with synthetic sample data. Figures are illustrative and are not actual internship dataset results.")

@st.cache_data
def make_data():
    rng = np.random.default_rng(42)
    n = 500
    age = rng.integers(18, 76, n)
    tenure = rng.integers(0, 11, n)
    balance = np.clip(rng.normal(85000, 65000, n), 0, 300000).round(0)
    products = rng.choice([1, 2, 3, 4], n, p=[0.22, 0.52, 0.20, 0.06])
    active = rng.choice([0, 1], n, p=[0.38, 0.62])
    countries = rng.choice(["France", "Germany", "Spain"], n, p=[0.5, 0.3, 0.2])
    # Synthetic churn tendency based on simple features, then sampled probabilistically.
    logit = -1.0 + 0.025 * (age - 45) - 0.18 * (products - 1) - 0.8 * active + 0.000002 * (balance - 85000)
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probability)
    segments = np.where(balance > 150000, "High Balance", np.where(products >= 3, "Multi-Product", np.where(active == 1, "Active Customer", "Low Engagement")))
    return pd.DataFrame({
        "Customer ID": [f"C{i:04d}" for i in range(1, n + 1)],
        "Age": age, "Tenure (Years)": tenure, "Balance (€)": balance,
        "Products": products, "Active Member": active,
        "Country": countries, "Churn": churn, "Segment": segments
    })

df = make_data()

st.sidebar.header("Filters")
countries = st.sidebar.multiselect("Country", options=sorted(df["Country"].unique()), default=sorted(df["Country"].unique()))
segments = st.sidebar.multiselect("Customer segment", options=sorted(df["Segment"].unique()), default=sorted(df["Segment"].unique()))
filtered = df[df["Country"].isin(countries) & df["Segment"].isin(segments)]

if filtered.empty:
    st.warning("No customers match the selected filters. Adjust the filters in the sidebar.")
else:
    total = len(filtered)
    churned = int(filtered["Churn"].sum())
    churn_rate = filtered["Churn"].mean() * 100
    active_rate = filtered["Active Member"].mean() * 100
    average_balance = filtered["Balance (€)"].mean()

    a, b, c, d = st.columns(4)
    a.metric("Customers", f"{total:,}")
    b.metric("Churned customers", f"{churned:,}")
    c.metric("Churn rate", f"{churn_rate:.1f}%")
    d.metric("Average balance", f"€{average_balance:,.0f}")

    left, right = st.columns(2)
    with left:
        churn_counts = filtered["Churn"].map({0: "Retained", 1: "Churned"}).value_counts().reset_index()
        churn_counts.columns = ["Status", "Customers"]
        fig = px.pie(churn_counts, names="Status", values="Customers", hole=0.45, title="Customer Retention vs Churn")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        by_country = filtered.groupby("Country", as_index=False)["Churn"].mean()
        by_country["Churn Rate (%)"] = by_country["Churn"] * 100
        fig = px.bar(by_country, x="Country", y="Churn Rate (%)", title="Illustrative Churn Rate by Country", text_auto=".1f")
        st.plotly_chart(fig, use_container_width=True)

    left2, right2 = st.columns(2)
    with left2:
        segment_counts = filtered["Segment"].value_counts().reset_index()
        segment_counts.columns = ["Segment", "Customers"]
        fig = px.bar(segment_counts, x="Segment", y="Customers", title="Customers by Segment", color="Segment")
        st.plotly_chart(fig, use_container_width=True)
    with right2:
        fig = px.histogram(filtered, x="Age", color=filtered["Churn"].map({0: "Retained", 1: "Churned"}),
                             title="Age Distribution by Churn Status", barmode="overlay", opacity=0.65)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sample customer records")
    display_df = filtered.copy()
    display_df["Churn Status"] = display_df["Churn"].map({0: "Retained", 1: "Churned"})
    display_df["Active Member"] = display_df["Active Member"].map({0: "No", 1: "Yes"})
    st.dataframe(display_df.drop(columns="Churn").head(25), use_container_width=True, hide_index=True)
    csv = display_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download filtered sample data (CSV)", data=csv, file_name="banking_churn_demo_data.csv", mime="text/csv")

st.markdown("---")
st.markdown("**Demo note:** This dashboard uses generated sample records for demonstration only. Replace the sample data with the real project dataset before presenting real-world findings.")
