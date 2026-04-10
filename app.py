import streamlit as st
import pandas as pd
import time
import plotly.express as px
import plotly.graph_objects as go

# Local imports
from data_generator import generate_data
from drift_detector import DriftDetector
from anomaly_model import AnomalyModel
from risk_classifier import classify_risk

st.set_page_config(page_title="DataPulse", layout="wide", page_icon="📈")

st.title("DataPulse 📈: Real-Time Behavioral Drift Detection")
st.markdown("Monitoring user behavior, detecting statistical drift, and classifying anomalies in real time.")

# ----------------------------------------------------
# 1. Data Loading and Processing Pipeline
# ----------------------------------------------------
@st.cache_data
def load_and_process_data():
    # Generate 1000 data points with injected drift and anomalies
    df = generate_data(1000)
    
    # 1. Detect Statistical Drift
    # Slide a window of 50 samples to compute rolling metrics
    detector = DriftDetector(window_size=50)
    df = detector.detect_drift(df, feature='value')
    
    # 2. ML Anomaly Detection (Isolation Forest)
    ml_model = AnomalyModel(contamination=0.03) # expecting 3% anomalies
    
    # Train the model on the first 200 samples (assuming this is our "clean baseline" before drift)
    baseline_df = df.iloc[:200]
    features_for_ml = ['value', 'rolling_mean', 'z_score']
    ml_model.train(baseline_df, features_for_ml)
    
    # Predict anomalies across the full dataset
    preds, scores = ml_model.predict(df, features_for_ml)
    df['ml_anomaly'] = preds
    df['ml_score'] = scores
    
    # 3. Final Risk Classification
    # Combines stats and ML
    df['Risk_Level'] = df.apply(classify_risk, axis=1)
    
    return df

df_full = load_and_process_data()

# ----------------------------------------------------
# 2. Sidebar & Simulation Controls
# ----------------------------------------------------
st.sidebar.header("Simulation Settings")
st.sidebar.markdown("Use the slider to simulate time progression over the generated dataset.")

max_steps = len(df_full)
show_all = st.sidebar.toggle("Show All Data at Once")

if show_all:
    current_step = max_steps
    st.sidebar.slider("Timeline Explorer", min_value=50, max_value=max_steps, value=max_steps, step=10, disabled=True)
else:
    current_step = st.sidebar.slider("Timeline Explorer", min_value=50, max_value=max_steps, value=150, step=10)

# Display some insight text in the sidebar
st.sidebar.info(
    "Data Info:\n"
    "- 0-400: Normal Behavior\n"
    "- 400-800: Drift Introduction\n"
    "- Scattered: Spikes (Anomalies)"
)

# ----------------------------------------------------
# 3. Dashboard Body
# ----------------------------------------------------
# Slicer based on timeline
df_current = df_full.iloc[:current_step]
current_row = df_full.iloc[current_step - 1]

# Render KPIs
st.subheader("Real-Time KPI Tracking")
kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)

total_events = current_step
suspicious_events = len(df_current[df_current['Risk_Level'] == 'Suspicious'])
fraud_events = len(df_current[df_current['Risk_Level'] == 'Fraudulent'])

kpi_col1.metric("Total Events Analyzed", total_events)
kpi_col2.metric("Current Window Mean", f"{current_row['rolling_mean']:.2f}")
kpi_col3.metric("Suspicious Activities", suspicious_events)
kpi_col4.metric("Fraudulent Activities", fraud_events)

# Alert System Component
st.markdown("---")
current_risk = current_row['Risk_Level']
if current_risk == 'Fraudulent':
    st.error(f"🚨 CRITICAL ALERT: Fraudulent activity detected at Step {current_step}! Extreme deviation and ML anomaly isolated.")
elif current_risk == 'Suspicious':
    st.warning(f"⚠️ WARNING: Suspicious behavior observed at Step {current_step}. Statistical drift detected.")
else:
    st.success("✅ System Status: Normal. No anomalies detected in the current window.")
st.markdown("---")

# ----------------------------------------------------
# 4. Main Visualizations
# ----------------------------------------------------

# Chart 1: Time Series of Values + Anomalies
st.subheader("Live Activity Stream (Scatter & Rolling Mean)")

fig1 = go.Figure()

# Background trace: All points
fig1.add_trace(go.Scatter(
    x=df_current.index, y=df_current['value'],
    mode='lines', name='Activity Value (e.g. Transaction $)',
    line=dict(color='lightgrey', width=1)
))

# Overlay Normal
normal_df = df_current[df_current['Risk_Level'] == 'Normal']
fig1.add_trace(go.Scatter(
    x=normal_df.index, y=normal_df['value'],
    mode='markers', name='Normal',
    marker=dict(color='blue', size=4)
))

# Overlay Suspicious
suspicious_df = df_current[df_current['Risk_Level'] == 'Suspicious']
fig1.add_trace(go.Scatter(
    x=suspicious_df.index, y=suspicious_df['value'],
    mode='markers', name='Suspicious',
    marker=dict(color='orange', size=8)
))

# Overlay Fraudulent
fraud_df = df_current[df_current['Risk_Level'] == 'Fraudulent']
fig1.add_trace(go.Scatter(
    x=fraud_df.index, y=fraud_df['value'],
    mode='markers', name='Fraudulent',
    marker=dict(color='red', size=10, symbol='x')
))

# Overlay Rolling Mean
fig1.add_trace(go.Scatter(
    x=df_current.index, y=df_current['rolling_mean'],
    mode='lines', name='Rolling Mean',
    line=dict(color='green', dash='dash', width=2)
))

fig1.update_layout(xaxis_title="Time Step (Events)", yaxis_title="Activity Value", height=400)
st.plotly_chart(fig1, use_container_width=True)

# ----------------------------------------------------
# Secondary Statistical Charts (Side-by-side)
# ----------------------------------------------------
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Statistical Z-Score Tracking")
    fig2 = px.line(df_current, x=df_current.index, y='z_score')
    fig2.add_hline(y=3, line_dash="solid", line_color="red", annotation_text="+3σ bound")
    fig2.add_hline(y=-3, line_dash="solid", line_color="red", annotation_text="-3σ bound")
    fig2.update_layout(yaxis_title="Z-Score", xaxis_title="Time Step", height=300)
    st.plotly_chart(fig2, use_container_width=True)
    
with chart_col2:
    st.subheader("Distribution Shift Tracking (KL Divergence)")
    fig3 = px.line(df_current, x=df_current.index, y='kl_divergence')
    fig3.update_layout(yaxis_title="KL Divergence", xaxis_title="Time Step", height=300)
    st.plotly_chart(fig3, use_container_width=True)

# ----------------------------------------------------
# 5. Data Table
# ----------------------------------------------------
st.subheader("Recent Activity Logs")
recent_logs = df_current.tail(15)[['timestamp', 'user_id', 'activity_type', 'value', 'z_score', 'ks_p_value', 'Risk_Level']]

# Color code risk levels
def color_risk(val):
    if val == 'Fraudulent':
        return 'background-color: #ffcccc'
    elif val == 'Suspicious':
        return 'background-color: #fff3cc'
    return ''

st.dataframe(recent_logs.style.map(color_risk, subset=['Risk_Level']), use_container_width=True)
