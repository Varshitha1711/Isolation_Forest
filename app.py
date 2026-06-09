import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

import plotly.express as px

# -------------------------------------
# PAGE CONFIG
# -------------------------------------

st.set_page_config(
    page_title="Isolation Forest Dashboard",
    layout="wide"
)

st.title("🔍 Isolation Forest Anomaly Detection Dashboard")

# -------------------------------------
# CREATE FOLDERS
# -------------------------------------

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# -------------------------------------
# SAMPLE DATA
# -------------------------------------

@st.cache_data
def load_sample_data():

    sample_file = "data/sample_dataset.csv"

    if os.path.exists(sample_file):
        return pd.read_csv(sample_file)

    np.random.seed(42)

    normal_data = np.random.randn(300, 2)

    anomalies = np.random.uniform(
        low=-8,
        high=8,
        size=(20, 2)
    )

    data = np.vstack([normal_data, anomalies])

    df = pd.DataFrame(
        data,
        columns=["Feature1", "Feature2"]
    )

    df.to_csv(sample_file, index=False)

    return df

# -------------------------------------
# FILE UPLOAD
# -------------------------------------

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    save_path = os.path.join(
        "data",
        uploaded_file.name
    )

    df.to_csv(save_path, index=False)

else:
    df = load_sample_data()

# -------------------------------------
# DATA OVERVIEW
# -------------------------------------

st.subheader("📄 Dataset Preview")

st.dataframe(df.head())

st.write(
    f"Rows: {df.shape[0]} | Columns: {df.shape[1]}"
)

# -------------------------------------
# HANDLE MISSING VALUES
# -------------------------------------

numeric_cols = df.select_dtypes(
    include=np.number
).columns

for col in numeric_cols:
    df[col] = df[col].fillna(
        df[col].mean()
    )

# -------------------------------------
# FEATURE SELECTION
# -------------------------------------

features = st.sidebar.multiselect(
    "Select Features",
    numeric_cols,
    default=list(numeric_cols)
)

if len(features) < 2:
    st.warning(
        "Please select at least 2 numeric features."
    )
    st.stop()

X = df[features]

# -------------------------------------
# SCALING
# -------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -------------------------------------
# SIDEBAR PARAMETERS
# -------------------------------------

st.sidebar.header("⚙ Model Parameters")

n_estimators = st.sidebar.slider(
    "Number of Trees",
    50,
    500,
    100
)

contamination = st.sidebar.slider(
    "Contamination",
    0.01,
    0.50,
    0.05
)

max_samples = st.sidebar.slider(
    "Max Samples",
    50,
    min(500, len(df)),
    min(256, len(df))
)

# -------------------------------------
# MODEL
# -------------------------------------

model = IsolationForest(
    n_estimators=n_estimators,
    contamination=contamination,
    max_samples=max_samples,
    random_state=42
)

model.fit(X_scaled)

# -------------------------------------
# PREDICTIONS
# -------------------------------------

predictions = model.predict(X_scaled)

scores = model.decision_function(
    X_scaled
)

df["Anomaly"] = predictions
df["Anomaly Score"] = scores

# -------------------------------------
# SAVE MODEL
# -------------------------------------

joblib.dump(
    model,
    "models/isolation_forest_model.pkl"
)

# -------------------------------------
# SAVE OUTPUT
# -------------------------------------

output_file = (
    "outputs/anomaly_detection_results.csv"
)

df.to_csv(
    output_file,
    index=False
)

# -------------------------------------
# RESULTS
# -------------------------------------

st.subheader("📊 Detection Results")

normal_count = (
    df["Anomaly"] == 1
).sum()

anomaly_count = (
    df["Anomaly"] == -1
).sum()

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Normal Records",
        normal_count
    )

with col2:
    st.metric(
        "Anomalies Found",
        anomaly_count
    )

# -------------------------------------
# SCATTER PLOT
# -------------------------------------

st.subheader("📈 Anomaly Visualization")

x_feature = st.selectbox(
    "Select X Feature",
    features,
    index=0
)

y_feature = st.selectbox(
    "Select Y Feature",
    features,
    index=1
)

plot_df = df.copy()

plot_df["Label"] = plot_df[
    "Anomaly"
].map({
    1: "Normal",
    -1: "Anomaly"
})

fig = px.scatter(
    plot_df,
    x=x_feature,
    y=y_feature,
    color="Label",
    title="Normal vs Anomaly Records"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# -------------------------------------
# ANOMALY SCORE HISTOGRAM
# -------------------------------------

st.subheader("📉 Anomaly Score Distribution")

hist_fig = px.histogram(
    df,
    x="Anomaly Score",
    nbins=30,
    title="Distribution of Anomaly Scores"
)

st.plotly_chart(
    hist_fig,
    use_container_width=True
)

# -------------------------------------
# CORRELATION HEATMAP
# -------------------------------------

st.subheader("🔥 Correlation Heatmap")

corr = X.corr()

heatmap = px.imshow(
    corr,
    text_auto=True,
    aspect="auto"
)

st.plotly_chart(
    heatmap,
    use_container_width=True
)

# -------------------------------------
# BOX PLOT
# -------------------------------------

st.subheader("📦 Feature Distribution")

box_feature = st.selectbox(
    "Select Feature",
    features
)

box_df = df.copy()

box_df["Label"] = box_df[
    "Anomaly"
].map({
    1: "Normal",
    -1: "Anomaly"
})

box_fig = px.box(
    box_df,
    y=box_feature,
    color="Label",
    title=f"{box_feature} Distribution"
)

st.plotly_chart(
    box_fig,
    use_container_width=True
)

# -------------------------------------
# RESULT TABLE
# -------------------------------------

st.subheader("📋 Result Dataset")

st.dataframe(df.head(50))

# -------------------------------------
# DOWNLOAD
# -------------------------------------

csv = df.to_csv(
    index=False
)

st.download_button(
    "⬇ Download Results",
    csv,
    "anomaly_detection_results.csv",
    "text/csv"
)

# -------------------------------------
# STATUS
# -------------------------------------

st.success(
    "Isolation Forest Model Trained Successfully!"
)

st.success(
    "Model saved to models/isolation_forest_model.pkl"
)

st.success(
    "Results saved to outputs/anomaly_detection_results.csv"
)
