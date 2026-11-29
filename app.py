
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="FreshBakes Anomaly Detection",
    page_icon="🥐",
    layout="wide"
)

st.title("🥐 FreshBakes Anomaly Detection Dashboard")
st.write("Detect unusual bakery sales patterns using Isolation Forest.")

# Load saved data and model
@st.cache_data
def load_data():
    features = pd.read_csv("data/daily_item_features.csv")
    validation = pd.read_csv("data/validation_anomalies.csv")

    features["date"] = pd.to_datetime(features["date"])
    validation["date"] = pd.to_datetime(validation["date"])

    return features, validation

@st.cache_resource
def load_model():
    return joblib.load("models/isolation_forest_pipeline.joblib")

features, validation = load_data()
model = load_model()

# Summary metrics
total_records = len(validation)
total_anomalies = (validation["status"] == "Anomaly").sum()
anomaly_percentage = total_anomalies / total_records * 100

col1, col2, col3 = st.columns(3)

col1.metric("Validation Records", f"{total_records:,}")
col2.metric("Detected Anomalies", f"{total_anomalies:,}")
col3.metric("Anomaly Rate", f"{anomaly_percentage:.2f}%")

st.divider()

# Anomaly records table
st.subheader("🚨 Detected Anomalous Records")

anomalies = validation[
    validation["status"] == "Anomaly"
].copy()

anomalies = anomalies.sort_values(
    "anomaly_score", ascending=False
)

st.caption(
    "Anomaly score: higher values indicate more unusual records. "
    "This is not a probability or confidence percentage."
)

st.dataframe(
    anomalies[
        [
            "date",
            "article",
            "total_quantity",
            "total_sales",
            "transaction_count",
            "anomaly_score"
        ]
    ],
    use_container_width=True
)

st.divider()

# Daily sales chart
st.subheader("📈 Daily Sales with Anomalies Highlighted")

daily_sales = (
    features.groupby("date")["total_sales"]
    .sum()
    .reset_index()
)

# Mark dates that contain at least one anomalous item record
anomaly_dates = anomalies["date"].drop_duplicates()

daily_sales["is_anomaly"] = daily_sales["date"].isin(
    anomaly_dates
)

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    daily_sales["date"],
    daily_sales["total_sales"],
    label="Daily Sales",
    linewidth=1.5
)

highlighted = daily_sales[daily_sales["is_anomaly"]]

ax.scatter(
    highlighted["date"],
    highlighted["total_sales"],
    color="red",
    label="Dates containing anomalous items",
    zorder=3
)

ax.set_title("FreshBakes Daily Sales Anomaly Detection")
ax.set_xlabel("Date")
ax.set_ylabel("Total Sales")
ax.legend()
ax.grid(True, alpha=0.3)

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.caption(
    "A highlighted date means at least one bakery item was "
    "flagged as anomalous on that date."
)
