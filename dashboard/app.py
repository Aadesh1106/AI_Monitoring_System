import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import pickle

# --- Page Config ---
st.set_page_config(
    page_title="Smart Refinery OS",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .reportview-container { background: #0E1117; }
    .kpi-card {
        background-color: #1E2130;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #00B4D8;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    .kpi-title { color: #A0AEC0; font-size: 14px; font-weight: 600; text-transform: uppercase; }
    .kpi-value { color: #FFFFFF; font-size: 28px; font-weight: 700; margin-top: 10px; }
    .alert-card-critical { background-color: rgba(255, 75, 75, 0.1); padding: 15px; border-radius: 8px; border-left: 5px solid #FF4B4B; margin-bottom: 10px; }
    .alert-card-warning { background-color: rgba(255, 170, 0, 0.1); padding: 15px; border-radius: 8px; border-left: 5px solid #FFAA00; margin-bottom: 10px; }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

@st.cache_data(ttl=10)
def load_data(filename):
    path = os.path.join(DATA_DIR, filename)
    try:
        df = pd.read_csv(path)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        return df
    except Exception as e:
        st.error(f"Error loading {filename}: {e}")
        return pd.DataFrame()

@st.cache_resource
def load_models():
    models = {}
    try:
        with open(os.path.join(MODEL_DIR, "rf_refinery.pkl"), 'rb') as f: models['rf_ref'] = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "iso_refinery.pkl"), 'rb') as f: models['iso_ref'] = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "scaler_refinery.pkl"), 'rb') as f: models['scaler_ref'] = pickle.load(f)

    except Exception as e:
        st.warning(f"Some models not found. Exception: {e}")
    return models

df_ref = load_data("refinery_data.csv")
models = load_models()

# --- Sidebar ---
st.sidebar.title("🏭 Smart Refinery OS")
st.sidebar.markdown("**Unified Intelligence Platform**")
st.sidebar.markdown("---")

st.sidebar.markdown("---")

pages = ["Refinery Overview", "Equipment Monitoring", "Maintenance Analytics"]
page = st.sidebar.radio("Navigation", pages)
df = df_ref

if df.empty:
    st.warning("Data not available. Please run data generator.")
    st.stop()

latest_time = df['Timestamp'].max()
latest_data = df[df['Timestamp'] == latest_time]

def create_gauge(title, value, min_v, max_v, warn_v, crit_v, format="%.1f"):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = value,
        number={'valueformat': format},
        title = {'text': title, 'font': {'size': 16}},
        gauge = {
            'axis': {'range': [min_v, max_v]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [min_v, warn_v], 'color': "rgba(0, 204, 150, 0.3)"},
                {'range': [warn_v, crit_v], 'color': "rgba(255, 170, 0, 0.3)"},
                {'range': [crit_v, max_v], 'color': "rgba(255, 75, 75, 0.3)"}
            ]
        }
    ))
    fig.update_layout(height=200, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    return fig

# ==========================================
# REFINERY PAGES
# ==========================================
if page == "Refinery Overview":
    st.title("Refinery Operations Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Avg Plant Health</div><div class="kpi-value">{df["HealthScore"].mean():.1f}%</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="kpi-card" style="border-left-color: #FF4B4B;"><div class="kpi-title">Critical Events</div><div class="kpi-value">{len(df[df["Status"] == "Critical"])}</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="kpi-card" style="border-left-color: #00CC96;"><div class="kpi-title">Operational Efficiency</div><div class="kpi-value">{(df["FlowRate"] / 60 * 100).mean():.1f}%</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="kpi-card" style="border-left-color: #AB63FA;"><div class="kpi-title">Active Equipment</div><div class="kpi-value">{df["Equipment"].nunique()}</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.plotly_chart(px.area(df.groupby(['Timestamp', 'Status']).size().reset_index(name='Count'), x='Timestamp', y='Count', color='Status', color_discrete_map={'Normal': '#00CC96', 'Warning': '#FFAA00', 'Critical': '#FF4B4B'}, title="Historical Status Trends").update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)'), use_container_width=True)
    with col2:
        st.plotly_chart(px.pie(values=df['Status'].value_counts().values, names=df['Status'].value_counts().index, hole=0.7, color=df['Status'].value_counts().index, color_discrete_map={'Normal': '#00CC96', 'Warning': '#FFAA00', 'Critical': '#FF4B4B'}, title="Current Status Distribution").update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)'), use_container_width=True)

elif page == "Equipment Monitoring":
    st.title("Live Equipment Monitoring & AI Predictions")
    selected_equip = st.selectbox("Select Equipment", df['Equipment'].unique())
    equip_data = df[df['Equipment'] == selected_equip].sort_values('Timestamp')
    latest_equip = equip_data.iloc[-1]
    
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.plotly_chart(create_gauge("Temperature (°C)", latest_equip['Temperature'], 0, 200, 85, 105), use_container_width=True)
    with col2: st.plotly_chart(create_gauge("Pressure (PSI)", latest_equip['Pressure'], 0, 250, 130, 155), use_container_width=True)
    with col3: st.plotly_chart(create_gauge("Vibration (mm/s)", latest_equip['Vibration'], 0, 2, 0.35, 0.75, "%.2f"), use_container_width=True)
    with col4: st.plotly_chart(create_gauge("RPM", latest_equip['RPM'], 0, 4000, 2800, 3200), use_container_width=True)

    metric = st.selectbox("Select Metric", ["Temperature", "Pressure", "Vibration", "RPM", "FlowRate"])
    st.plotly_chart(px.line(equip_data, x='Timestamp', y=metric, title=f"{metric} Trend for {selected_equip}").update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)'), use_container_width=True)

    st.markdown("---")
    st.subheader("🤖 AI Predictive Anomaly Detection Feature")
    col_ai1, col_ai2 = st.columns([2, 1])
    with col_ai1:
        viz_data = df.copy()
        if 'iso_ref' in models and 'scaler_ref' in models:
            X = viz_data[["Temperature", "Pressure", "Vibration", "RPM", "FlowRate"]].values
            viz_data['Is_Anomaly'] = models['iso_ref'].predict(models['scaler_ref'].transform(X))
            viz_data['Anomaly_Label'] = viz_data['Is_Anomaly'].map({1: 'Normal', -1: 'Anomaly'})
        else:
            viz_data['Anomaly_Label'] = np.where(viz_data['Status'] == 'Critical', 'Anomaly', 'Normal')
        st.plotly_chart(px.scatter(viz_data, x='Temperature', y='Vibration', color='Anomaly_Label', color_discrete_map={'Normal': '#00CC96', 'Anomaly': '#FF4B4B'}, hover_data=['Equipment', 'Timestamp']).update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)'), use_container_width=True)
    with col_ai2:
        st.write("**Recent Equipment Alerts**")
        for _, row in df[df['Status'].isin(['Warning', 'Critical'])].sort_values('Timestamp', ascending=False).head(5).iterrows():
            if row['Status'] == 'Critical':
                st.markdown(f'<div class="alert-card-critical"><strong>CRITICAL:</strong> {row["Equipment"]}<br><small>{row["Timestamp"]}</small></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="alert-card-warning"><strong>WARNING:</strong> {row["Equipment"]}<br><small>{row["Timestamp"]}</small></div>', unsafe_allow_html=True)

elif page == "Maintenance Analytics":
    st.title("Maintenance & Health Analytics")
    latest_health = df.loc[df.groupby('Equipment')['Timestamp'].idxmax()][['Equipment', 'HealthScore', 'FailureProbability']].sort_values('HealthScore')
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.bar(latest_health, x='HealthScore', y='Equipment', orientation='h', color='HealthScore', color_continuous_scale=['red', 'yellow', 'green'], title="Health Score (%)").update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)'), use_container_width=True)
    with col2:
        st.plotly_chart(px.bar(latest_health, x='FailureProbability', y='Equipment', orientation='h', color='FailureProbability', color_continuous_scale=['green', 'yellow', 'red'], title="Failure Probability").update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)'), use_container_width=True)


