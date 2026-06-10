import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import pickle
import time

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
        with open(os.path.join(MODEL_DIR, "le_refinery.pkl"), 'rb') as f: models['le_ref'] = pickle.load(f)

    except Exception as e:
        st.warning(f"Some models not found. Exception: {e}")
    return models

def parse_telemetry_df(df):
    required = ['Timestamp [-1]', 'Object Name', 'Description', 'Event Text']
    for col in required:
        if col not in df.columns:
            return pd.DataFrame()
    
    df = df.copy()
    df['dt'] = pd.to_datetime(df['Timestamp [-1]'], format="%b-%d-%Y %H:%M:%S.%f", errors='coerce')
    failed_dt = df['dt'].isna()
    if failed_dt.any():
        df.loc[failed_dt, 'dt'] = pd.to_datetime(df.loc[failed_dt, 'Timestamp [-1]'], errors='coerce')
    
    df = df.sort_values('dt').reset_index(drop=True)
    
    pumps = {
        'MP1': {'Status': 'STOPPED', 'Available': 'YES', 'SuctionLow': 'NO', 'SealFailureDE': 'NO', 'SealFailureNDE': 'NO', 'OtherRunning': 'NO',
                'SuctionLow_Time': '', 'SealFailureDE_Time': '', 'SealFailureNDE_Time': '', 'OtherRunning_Time': '', 'Available_Time': ''},
        'MP2': {'Status': 'STOPPED', 'Available': 'YES', 'SuctionLow': 'NO', 'SealFailureDE': 'NO', 'SealFailureNDE': 'NO', 'OtherRunning': 'NO',
                'SuctionLow_Time': '', 'SealFailureDE_Time': '', 'SealFailureNDE_Time': '', 'OtherRunning_Time': '', 'Available_Time': ''},
        'MP3': {'Status': 'STOPPED', 'Available': 'YES', 'SuctionLow': 'NO', 'SealFailureDE': 'NO', 'SealFailureNDE': 'NO', 'OtherRunning': 'NO',
                'SuctionLow_Time': '', 'SealFailureDE_Time': '', 'SealFailureNDE_Time': '', 'OtherRunning_Time': '', 'Available_Time': ''},
        'MP4': {'Status': 'STOPPED', 'Available': 'YES', 'SuctionLow': 'NO', 'SealFailureDE': 'NO', 'SealFailureNDE': 'NO', 'OtherRunning': 'NO',
                'SuctionLow_Time': '', 'SealFailureDE_Time': '', 'SealFailureNDE_Time': '', 'OtherRunning_Time': '', 'Available_Time': ''}
    }
    
    history = []
    
    for idx, row in df.iterrows():
        obj = str(row['Object Name'])
        text = str(row['Event Text'])
        timestamp = row['Timestamp [-1]']
        
        val_yes = 'YES' if "'YES'" in text else 'NO' if "'NO'" in text else None
        val_run_stop = 'RUNNING' if "'RUN'" in text else 'STOPPED' if "'STOP'" in text else 'INVALID' if "'INVALID'" in text else None
        val_alarm_clear = 'YES' if any(x in text for x in ["'ALARM'", "'YES'"]) else 'NO' if any(x in text for x in ["'NORMAL'", "'NO'"]) else None
        
        # Identify target pump
        pump = None
        if 'MP1' in obj or '102A' in obj:
            pump = 'MP1'
        elif 'MP2' in obj or '102B' in obj:
            pump = 'MP2'
        elif 'MP3' in obj or '102C' in obj:
            pump = 'MP3'
        elif 'MP4' in obj or '102D' in obj:
            pump = 'MP4'
            
        if pump:
            if 'AVALBLE' in obj and val_yes:
                if val_yes != pumps[pump]['Available']:
                    pumps[pump]['Available'] = val_yes
                    pumps[pump]['Available_Time'] = timestamp if val_yes == 'NO' else ''
            elif 'SUCL' in obj and val_yes:
                if val_yes != pumps[pump]['SuctionLow']:
                    pumps[pump]['SuctionLow'] = val_yes
                    pumps[pump]['SuctionLow_Time'] = timestamp if val_yes == 'YES' else ''
            elif 'SLFL' in obj and val_yes:
                if val_yes != pumps[pump]['SealFailureDE']:
                    pumps[pump]['SealFailureDE'] = val_yes
                    pumps[pump]['SealFailureDE_Time'] = timestamp if val_yes == 'YES' else ''
            elif 'SFND' in obj and val_yes:
                if val_yes != pumps[pump]['SealFailureNDE']:
                    pumps[pump]['SealFailureNDE'] = val_yes
                    pumps[pump]['SealFailureNDE_Time'] = timestamp if val_yes == 'YES' else ''
            elif '23RN' in obj and val_alarm_clear:
                if val_alarm_clear != pumps[pump]['OtherRunning']:
                    pumps[pump]['OtherRunning'] = val_alarm_clear
                    pumps[pump]['OtherRunning_Time'] = timestamp if val_alarm_clear == 'YES' else ''
            elif ('STOP-ST' in obj or 'RFB-ST' in obj or '102' in obj) and val_run_stop:
                pumps[pump]['Status'] = val_run_stop
        
        # Collect active alarms for this row
        active_list = []
        for p in ['MP1', 'MP2', 'MP3', 'MP4']:
            if pumps[p]['SuctionLow'] == 'YES':
                active_list.append(f"{p} Low Suction")
            if pumps[p]['SealFailureDE'] == 'YES':
                active_list.append(f"{p} DE Seal Fail")
            if pumps[p]['SealFailureNDE'] == 'YES':
                active_list.append(f"{p} NDE Seal Fail")
            if pumps[p]['Available'] == 'NO':
                active_list.append(f"{p} Offline")
            if pumps[p]['OtherRunning'] == 'YES':
                active_list.append(f"{p} Simultaneous Run")
        alarms_str = ", ".join(active_list) if active_list else "None"
        
        history.append({
            'Timestamp': timestamp,
            'dt': row['dt'] if 'dt' in row and not pd.isna(row['dt']) else timestamp,
            'Object Name': obj,
            'Description': row['Description'],
            'Event Text': text,
            'Active Alarms': alarms_str,
            
            'MP1_Status': pumps['MP1']['Status'],
            'MP1_Available': pumps['MP1']['Available'],
            'MP1_SuctionLow': pumps['MP1']['SuctionLow'],
            'MP1_SealFailureDE': pumps['MP1']['SealFailureDE'],
            'MP1_SealFailureNDE': pumps['MP1']['SealFailureNDE'],
            'MP1_OtherRunning': pumps['MP1']['OtherRunning'],
            'MP1_SuctionLow_Time': pumps['MP1']['SuctionLow_Time'],
            'MP1_SealFailureDE_Time': pumps['MP1']['SealFailureDE_Time'],
            'MP1_SealFailureNDE_Time': pumps['MP1']['SealFailureNDE_Time'],
            'MP1_OtherRunning_Time': pumps['MP1']['OtherRunning_Time'],
            'MP1_Available_Time': pumps['MP1']['Available_Time'],
            
            'MP2_Status': pumps['MP2']['Status'],
            'MP2_Available': pumps['MP2']['Available'],
            'MP2_SuctionLow': pumps['MP2']['SuctionLow'],
            'MP2_SealFailureDE': pumps['MP2']['SealFailureDE'],
            'MP2_SealFailureNDE': pumps['MP2']['SealFailureNDE'],
            'MP2_OtherRunning': pumps['MP2']['OtherRunning'],
            'MP2_SuctionLow_Time': pumps['MP2']['SuctionLow_Time'],
            'MP2_SealFailureDE_Time': pumps['MP2']['SealFailureDE_Time'],
            'MP2_SealFailureNDE_Time': pumps['MP2']['SealFailureNDE_Time'],
            'MP2_OtherRunning_Time': pumps['MP2']['OtherRunning_Time'],
            'MP2_Available_Time': pumps['MP2']['Available_Time'],
            
            'MP3_Status': pumps['MP3']['Status'],
            'MP3_Available': pumps['MP3']['Available'],
            'MP3_SuctionLow': pumps['MP3']['SuctionLow'],
            'MP3_SealFailureDE': pumps['MP3']['SealFailureDE'],
            'MP3_SealFailureNDE': pumps['MP3']['SealFailureNDE'],
            'MP3_OtherRunning': pumps['MP3']['OtherRunning'],
            'MP3_SuctionLow_Time': pumps['MP3']['SuctionLow_Time'],
            'MP3_SealFailureDE_Time': pumps['MP3']['SealFailureDE_Time'],
            'MP3_SealFailureNDE_Time': pumps['MP3']['SealFailureNDE_Time'],
            'MP3_OtherRunning_Time': pumps['MP3']['OtherRunning_Time'],
            'MP3_Available_Time': pumps['MP3']['Available_Time'],
            
            'MP4_Status': pumps['MP4']['Status'],
            'MP4_Available': pumps['MP4']['Available'],
            'MP4_SuctionLow': pumps['MP4']['SuctionLow'],
            'MP4_SealFailureDE': pumps['MP4']['SealFailureDE'],
            'MP4_SealFailureNDE': pumps['MP4']['SealFailureNDE'],
            'MP4_OtherRunning': pumps['MP4']['OtherRunning'],
            'MP4_SuctionLow_Time': pumps['MP4']['SuctionLow_Time'],
            'MP4_SealFailureDE_Time': pumps['MP4']['SealFailureDE_Time'],
            'MP4_SealFailureNDE_Time': pumps['MP4']['SealFailureNDE_Time'],
            'MP4_OtherRunning_Time': pumps['MP4']['OtherRunning_Time'],
            'MP4_Available_Time': pumps['MP4']['Available_Time']
        })
    return pd.DataFrame(history)

def parse_station_sheet(df, sheet_name):
    # 1. Find Time row
    time_idx = None
    for idx, row in df.iterrows():
        val = str(row[0]).strip().lower()
        if val == 'time':
            time_idx = idx
            break
            
    if time_idx is None:
        return pd.DataFrame()
        
    # 2. Find first data row (starts with a digit or contains date separators)
    first_data_idx = None
    for idx in range(time_idx + 1, len(df)):
        first_cell = str(df.iloc[idx, 0]).strip()
        if first_cell and first_cell != 'nan' and (first_cell[0].isdigit() or '-' in first_cell or '/' in first_cell):
            first_data_idx = idx
            break
            
    if first_data_idx is None:
        return pd.DataFrame()
        
    # 3. Build column names by merging non-empty headers vertically
    cols = []
    for col_j in range(df.shape[1]):
        header_parts = []
        for row_i in range(time_idx, first_data_idx):
            val = str(df.iloc[row_i, col_j]).strip()
            if val and val != 'nan' and val not in header_parts:
                header_parts.append(val)
        col_name = " ".join(header_parts) if header_parts else f"Col_{col_j}"
        cols.append(col_name)
        
    # Slice the data rows
    data_df = df.iloc[first_data_idx:].copy()
    data_df.columns = cols
    
    # Drop rows where TIME is nan or empty
    data_df = data_df.dropna(subset=[cols[0]])
    data_df = data_df[data_df[cols[0]].astype(str).str.strip() != '']
    
    history = []
    
    # 4. Map columns dynamically matching typical sheet variants
    bp1_col = next((c for c in cols if any(x in c.lower() for x in ['bp1', 'bp-a', '101a', 'booster pump currents bp1']) and not any(y in c.lower() for y in ['basket', 'filter', 'temp', 'casing', 'bearing'])), None)
    bp2_col = next((c for c in cols if any(x in c.lower() for x in ['bp2', 'bp-b', '101b', 'booster pump currents bp2']) and not any(y in c.lower() for y in ['basket', 'filter', 'temp', 'casing', 'bearing'])), None)
    bp3_col = next((c for c in cols if any(x in c.lower() for x in ['bp3', 'bp-c', '101c']) and not any(y in c.lower() for y in ['basket', 'filter', 'temp', 'casing', 'bearing'])), None)
    bp4_col = next((c for c in cols if any(x in c.lower() for x in ['bp4', 'bp-d', '101d']) and not any(y in c.lower() for y in ['basket', 'filter', 'temp', 'casing', 'bearing'])), None)
    
    # Fallback to Mainline Pumps or Pressure/Flow headers
    mp1_col = next((c for c in cols if any(x in c.lower() for x in ['mp1', 'mp-a', 'mp-1', 'm/l press', 'outlet pressure']) and not any(y in c.lower() for y in ['basket', 'filter', 'temp', 'casing', 'bearing'])), None)
    mp2_col = next((c for c in cols if any(x in c.lower() for x in ['mp2', 'mp-b', 'mp-2']) and not any(y in c.lower() for y in ['basket', 'filter', 'temp', 'casing', 'bearing'])), None)
    mp3_col = next((c for c in cols if any(x in c.lower() for x in ['mp3', 'mp-c', 'mp-3']) and not any(y in c.lower() for y in ['basket', 'filter', 'temp', 'casing', 'bearing'])), None)
    mp4_col = next((c for c in cols if any(x in c.lower() for x in ['mp4', 'mp-d', 'mp-4']) and not any(y in c.lower() for y in ['basket', 'filter', 'temp', 'casing', 'bearing'])), None)
    
    suction_col = next((c for c in cols if any(x in c.lower() for x in ['suction', 'inlet'])), None)
    flow_col = next((c for c in cols if 'flow' in c.lower()), None)
    qty_col = next((c for c in cols if any(x in c.lower() for x in ['qty', 'quantity', 'volume', 'batch', 'mfm'])), None)
    
    for idx, row in data_df.iterrows():
        timestamp = str(row[cols[0]])
        
        # Read currents / status values
        bp1_cur = pd.to_numeric(row[bp1_col], errors='coerce') if bp1_col else None
        bp2_cur = pd.to_numeric(row[bp2_col], errors='coerce') if bp2_col else None
        bp3_cur = pd.to_numeric(row[bp3_col], errors='coerce') if bp3_col else None
        bp4_cur = pd.to_numeric(row[bp4_col], errors='coerce') if bp4_col else None
        
        mp1_cur = pd.to_numeric(row[mp1_col], errors='coerce') if mp1_col else None
        mp2_cur = pd.to_numeric(row[mp2_col], errors='coerce') if mp2_col else None
        mp3_cur = pd.to_numeric(row[mp3_col], errors='coerce') if mp3_col else None
        mp4_cur = pd.to_numeric(row[mp4_col], errors='coerce') if mp4_col else None
        
        suction_press = pd.to_numeric(row[suction_col], errors='coerce') if suction_col else 5.0
        flow_rate = pd.to_numeric(row[flow_col], errors='coerce') if flow_col else 0.0
        
        # Ensure scalars if duplicate column names return series
        if isinstance(bp1_cur, pd.Series): bp1_cur = bp1_cur.iloc[0]
        if isinstance(bp2_cur, pd.Series): bp2_cur = bp2_cur.iloc[0]
        if isinstance(bp3_cur, pd.Series): bp3_cur = bp3_cur.iloc[0]
        if isinstance(bp4_cur, pd.Series): bp4_cur = bp4_cur.iloc[0]
        
        if isinstance(mp1_cur, pd.Series): mp1_cur = mp1_cur.iloc[0]
        if isinstance(mp2_cur, pd.Series): mp2_cur = mp2_cur.iloc[0]
        if isinstance(mp3_cur, pd.Series): mp3_cur = mp3_cur.iloc[0]
        if isinstance(mp4_cur, pd.Series): mp4_cur = mp4_cur.iloc[0]
        
        if isinstance(suction_press, pd.Series): suction_press = suction_press.iloc[0]
        if isinstance(flow_rate, pd.Series): flow_rate = flow_rate.iloc[0]
        
        # Clamp negative values to 0.0 defensively
        if bp1_cur is not None and bp1_cur < 0: bp1_cur = 0.0
        if bp2_cur is not None and bp2_cur < 0: bp2_cur = 0.0
        if bp3_cur is not None and bp3_cur < 0: bp3_cur = 0.0
        if bp4_cur is not None and bp4_cur < 0: bp4_cur = 0.0
        
        if mp1_cur is not None and mp1_cur < 0: mp1_cur = 0.0
        if mp2_cur is not None and mp2_cur < 0: mp2_cur = 0.0
        if mp3_cur is not None and mp3_cur < 0: mp3_cur = 0.0
        if mp4_cur is not None and mp4_cur < 0: mp4_cur = 0.0
        
        if suction_press is not None and suction_press < 0: suction_press = 0.0
        if flow_rate is not None and flow_rate < 0: flow_rate = 0.0
        
        # Format display text and running status mapping
        if bp1_cur is not None:
            mp1_status = 'RUNNING' if bp1_cur > 10 else 'STOPPED'
            mp1_val = f"{bp1_cur:.1f}A"
        elif mp1_cur is not None:
            if 'press' in mp1_col.lower():
                mp1_status = 'RUNNING' if mp1_cur > 5.0 else 'STOPPED'
                mp1_val = f"{mp1_cur:.2f} bar"
            else:
                mp1_status = 'RUNNING' if mp1_cur > 10 else 'STOPPED'
                mp1_val = f"{mp1_cur:.1f}A"
        else:
            mp1_status = 'RUNNING' if flow_rate > 10 else 'STOPPED'
            mp1_val = f"{flow_rate:.1f} m3/h" if flow_rate > 0 else "0.0 m3/h"
            
        if bp2_cur is not None:
            mp2_status = 'RUNNING' if bp2_cur > 10 else 'STOPPED'
            mp2_val = f"{bp2_cur:.1f}A"
        elif mp2_cur is not None:
            mp2_status = 'RUNNING' if mp2_cur > 10 else 'STOPPED'
            mp2_val = f"{mp2_cur:.1f}A"
        else:
            mp2_status = 'STOPPED'
            mp2_val = "0.0A"
            
        mp3_status = 'RUNNING' if (bp3_cur is not None and bp3_cur > 10) or (mp3_cur is not None and mp3_cur > 10) else 'STOPPED'
        mp4_status = 'RUNNING' if (bp4_cur is not None and bp4_cur > 10) or (mp4_cur is not None and mp4_cur > 10) else 'STOPPED'
        
        suction_press = 5.0 if pd.isna(suction_press) else suction_press
        
        # Suction low mapping
        suction_low_mp1 = 'YES' if (suction_press < 2.0 and mp1_status == 'RUNNING') else 'NO'
        suction_low_mp2 = 'YES' if (suction_press < 2.0 and mp2_status == 'RUNNING') else 'NO'
        
        qty_val = pd.to_numeric(row[qty_col], errors='coerce') if qty_col else None
        if isinstance(qty_val, pd.Series): qty_val = qty_val.iloc[0]
        
        desc = f"Suction Pressure: {suction_press:.2f} bar"
        event_text = f"BP1: {mp1_val} | BP2: {mp2_val} | Suction: {suction_press:.2f} bar"
        if flow_rate > 0:
            event_text += f" | Flow: {flow_rate:.1f}"
            
        history.append({
            'Timestamp': timestamp,
            'dt': pd.to_datetime(timestamp, errors='coerce'),
            'Object Name': f"STATION-{sheet_name}",
            'Description': desc,
            'Event Text': event_text,
            'TotalQty': round(qty_val, 1) if qty_val is not None and not pd.isna(qty_val) else None,
            'MP1_Status': mp1_status,
            'MP1_Available': 'YES',
            'MP1_SuctionLow': suction_low_mp1,
            'MP1_SealFailureDE': 'NO',
            'MP1_SealFailureNDE': 'NO',
            'MP1_OtherRunning': 'NO',
            
            'MP2_Status': mp2_status,
            'MP2_Available': 'YES',
            'MP2_SuctionLow': suction_low_mp2,
            'MP2_SealFailureDE': 'NO',
            'MP2_SealFailureNDE': 'NO',
            'MP2_OtherRunning': 'NO',
            
            'MP3_Status': mp3_status,
            'MP3_Available': 'YES',
            'MP3_SuctionLow': 'NO',
            'MP3_SealFailureDE': 'NO',
            'MP3_SealFailureNDE': 'NO',
            'MP3_OtherRunning': 'NO',
            
            'MP4_Status': mp4_status,
            'MP4_Available': 'YES',
            'MP4_SuctionLow': 'NO',
            'MP4_SealFailureDE': 'NO',
            'MP4_SealFailureNDE': 'NO',
            'MP4_OtherRunning': 'NO'
        })
        
    hist_df = pd.DataFrame(history)
    if not hist_df.empty:
        hist_df['dt'] = pd.to_datetime(hist_df['Timestamp'], errors='coerce')
        failed_dt = hist_df['dt'].isna()
        if failed_dt.any():
            hist_df.loc[failed_dt, 'dt'] = pd.date_range(start='2026-06-08', periods=failed_dt.sum(), freq='h')
        hist_df = hist_df.sort_values('dt').reset_index(drop=True)
    return hist_df

@st.cache_data
def load_telemetry_data():
    path = os.path.join(BASE_DIR, "MP-STS.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    return parse_telemetry_df(df)

@st.cache_data
def parse_uploaded_file(uploaded_file, selected_sheet=None):
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
            return parse_telemetry_df(df), None
        else:
            xl = pd.ExcelFile(uploaded_file)
            sheets = xl.sheet_names
            station_sheets = [s for s in sheets if any(x in s.upper() for x in ['TROMBAY #1', 'VASHI #1', 'KHOPOLI #2', 'TALEGAON #1', 'LONI', 'HAZARWADI', 'PAKNI'])]
            
            if station_sheets:
                target_sheet = selected_sheet if selected_sheet in station_sheets else station_sheets[0]
                df = pd.read_excel(uploaded_file, sheet_name=target_sheet, header=None)
                return parse_station_sheet(df, target_sheet), station_sheets
            else:
                df = pd.read_excel(uploaded_file, sheet_name=sheets[0])
                return parse_telemetry_df(df), None
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return pd.DataFrame(), None


df_ref = load_data("refinery_data.csv")
if not df_ref.empty and "Density" not in df_ref.columns:
    df_ref["Density"] = 800.0 + np.random.normal(0, 5.0, size=len(df_ref))
models = load_models()


# --- Sidebar ---
st.sidebar.title("🏭 Smart Refinery OS")
st.sidebar.markdown("**Unified Intelligence Platform**")
st.sidebar.markdown("---")

# Data Source selection in sidebar
st.sidebar.subheader("Select Data Source")
data_source = st.sidebar.radio(
    "Data Source", 
    ["Simulated Refinery Data", "Real-Time Pipeline Excel"],
    help="Select 'Real-Time Pipeline Excel' to run the dashboard pages on your live Excel telemetry dataset."
)

st.sidebar.markdown("---")

pages = ["Refinery Overview", "Equipment Monitoring", "Maintenance Analytics", "Booster Pump Telemetry"]
page = st.sidebar.radio("Navigation", pages)

# Helper functions for calculations
def _compute_health_score(row):
    temp_score = max(0, 100 - max(0, (row["Temperature"] - 70) * 1.5))
    pressure_score = max(0, 100 - max(0, (row["Pressure"] - 110) * 1.2))
    vibration_score = max(0, 100 - row["Vibration"] * 80)
    rpm_score = max(0, min(100, (row["RPM"] - 1500) / 18))
    flow_score = max(0, min(100, row["FlowRate"] * 1.8))
    health = (temp_score * 0.25 + pressure_score * 0.25 + vibration_score * 0.20 + rpm_score * 0.15 + flow_score * 0.15)
    return round(min(max(health, 0), 100), 1)

def _compute_failure_probability(row):
    health = row["HealthScore"]
    prob = max(0, min(1, (100 - health) / 100 + np.random.normal(0, 0.05)))
    return round(prob, 3)

def parse_any_sheet_to_refinery_format(df_s, sheet_name):
    # Find Time row
    time_idx = None
    for idx, row in df_s.iterrows():
        val = str(row[0]).strip().lower()
        if val == 'time':
            time_idx = idx
            break
            
    if time_idx is None:
        return pd.DataFrame()
        
    # Find first data row
    first_data_idx = None
    for idx in range(time_idx + 1, len(df_s)):
        first_cell = str(df_s.iloc[idx, 0]).strip()
        if first_cell and first_cell != 'nan' and (first_cell[0].isdigit() or '-' in first_cell or '/' in first_cell):
            first_data_idx = idx
            break
            
    if first_data_idx is None:
        return pd.DataFrame()
        
    # Build column names
    cols = []
    for col_j in range(df_s.shape[1]):
        header_parts = []
        for row_i in range(time_idx, first_data_idx):
            val = str(df_s.iloc[row_i, col_j]).strip()
            if val and val != 'nan' and val not in header_parts:
                header_parts.append(val)
        col_name = " ".join(header_parts) if header_parts else f"Col_{col_j}"
        cols.append(col_name)
        
    # Slice the data rows
    data_df = df_s.iloc[first_data_idx:].copy()
    data_df.columns = cols
    
    # Drop rows where TIME is empty
    data_df = data_df.dropna(subset=[cols[0]])
    data_df = data_df[data_df[cols[0]].astype(str).str.strip() != '']
    
    records = []
    
    temp_col = next((c for c in cols if any(x in c.lower() for x in ['temp', 'temp.', 'temperature'])), None)
    press_col = next((c for c in cols if any(x in c.lower() for x in ['disch. hdr', 'disch', 'discharge', 'outlet pressure', 'm/l press', 'outlet press', 'outlet'])), None)
    if not press_col:
        press_col = next((c for c in cols if any(x in c.lower() for x in ['suction', 'inlet'])), None)
        
    flow_col = next((c for c in cols if any(x in c.lower() for x in ['flow rate', 'flowrate', 'flow'])), None)
    curr_cols = [c for c in cols if any(x in c.lower() for x in ['current', 'amp', 'bp1', 'bp2', 'bp3', 'bp4', 'mp1', 'mp2', 'mp3', 'mp4'])]
    qty_col = next((c for c in cols if any(x in c.lower() for x in ['qty', 'quantity', 'volume', 'batch', 'mfm'])), None)
    density_col = next((c for c in cols if any(x in c.lower() for x in ['density', 'desnsity', 'dens'])), None)
    
    for idx, row in data_df.iterrows():
        timestamp_str = str(row[cols[0]])
        
        # Temp handling: Keep raw value from Excel, no synthetic updates
        temp_val = 0.0
        if temp_col:
            val = row[temp_col]
            if isinstance(val, pd.Series):
                val = val.iloc[0]
            t_num = pd.to_numeric(val, errors='coerce')
            if not pd.isna(t_num):
                temp_val = float(t_num)
        
        # Press handling: handle Series properly
        press_val = 0.0
        if press_col:
            val = row[press_col]
            if isinstance(val, pd.Series):
                val = val.iloc[0]
            p_num = pd.to_numeric(val, errors='coerce')
            if not pd.isna(p_num):
                press_val = float(p_num)
        
        if press_val <= 0:
            press_val = 115.0 + np.random.normal(0, 2.0)
        else:
            if press_val < 80:
                press_val = press_val * 14.5
                if press_val < 20: 
                    press_val = 112.0
        
        # Flow handling: handle Series properly
        flow_val = 0.0
        if flow_col:
            val = row[flow_col]
            if isinstance(val, pd.Series):
                val = val.iloc[0]
            f_num = pd.to_numeric(val, errors='coerce')
            if not pd.isna(f_num):
                flow_val = float(f_num)
                
        if flow_val <= 0:
            pumps_running = False
            for cc in curr_cols:
                val_c = row[cc]
                if isinstance(val_c, pd.Series):
                    val_c = val_c.iloc[0]
                c_val = pd.to_numeric(val_c, errors='coerce')
                if c_val and c_val > 10:
                    pumps_running = True
                    break
            if pumps_running:
                flow_val = 52.0 + np.random.normal(0, 1.5)
            else:
                flow_val = 0.0
        else:
            if flow_val > 80:
                flow_val = flow_val * 0.5 + 5.0
            
        max_curr = 0.0
        for cc in curr_cols:
            val_c = row[cc]
            if isinstance(val_c, pd.Series):
                val_c = val_c.iloc[0]
            c_val = pd.to_numeric(val_c, errors='coerce')
            if c_val and not pd.isna(c_val):
                max_curr = max(max_curr, c_val)
                
        if max_curr > 10.0:
            rpm_val = int(2900 + np.random.normal(0, 50))
            vib_val = round(0.18 + np.random.normal(0, 0.04), 4)
        else:
            if flow_val > 5.0:
                rpm_val = int(2900 + np.random.normal(0, 50))
                vib_val = round(0.18 + np.random.normal(0, 0.04), 4)
            else:
                rpm_val = 0
                vib_val = round(0.02 + np.random.normal(0, 0.005), 4)
                
        vib_val = max(0.01, vib_val)
        
        qty_val = None
        if qty_col:
            val_q = row[qty_col]
            if isinstance(val_q, pd.Series):
                val_q = val_q.iloc[0]
            qty_val = pd.to_numeric(val_q, errors='coerce')
            
        density_val = 800.0
        if density_col:
            val_d = row[density_col]
            if isinstance(val_d, pd.Series):
                val_d = val_d.iloc[0]
            d_num = pd.to_numeric(val_d, errors='coerce')
            if not pd.isna(d_num):
                density_val = float(d_num)
        
        records.append({
            "Timestamp": timestamp_str,
            "Equipment": sheet_name,
            "Temperature": round(temp_val, 2),
            "Pressure": round(press_val, 2),
            "Vibration": round(vib_val, 4),
            "RPM": int(rpm_val),
            "FlowRate": round(flow_val, 2),
            "Density": round(density_val, 2),
            "TotalQty": round(qty_val, 1) if qty_val is not None and not pd.isna(qty_val) else None
        })
        
    df_res = pd.DataFrame(records)
    if not df_res.empty:
        df_res['Timestamp'] = pd.to_datetime(df_res['Timestamp'], dayfirst=True, errors='coerce')
        failed_dt = df_res['Timestamp'].isna()
        if failed_dt.any():
            df_res.loc[failed_dt, 'Timestamp'] = pd.date_range(start='2026-06-01', periods=failed_dt.sum(), freq='h')
        df_res = df_res.sort_values('Timestamp').reset_index(drop=True)
    return df_res

@st.cache_data(ttl=60)
def load_all_excel_data():
    excel_path = os.path.join(BASE_DIR, "HPCL_MPSPL_DAY_TEMPLATES_2026-06-08_17-33-00.xlsx")
    if not os.path.exists(excel_path):
        return pd.DataFrame()
    try:
        xl = pd.ExcelFile(excel_path)
        sheets = xl.sheet_names
        station_sheets = [s for s in sheets if any(x in s.upper() for x in ['TROMBAY #1', 'VASHI #1', 'KHOPOLI #2', 'TALEGAON #1', 'LONI', 'HAZARWADI', 'PAKNI'])]
        
        all_dfs = []
        for s in station_sheets:
            try:
                df_s = pd.read_excel(excel_path, sheet_name=s, header=None)
                parsed_df = parse_any_sheet_to_refinery_format(df_s, s)
                if not parsed_df.empty:
                    all_dfs.append(parsed_df)
            except Exception as e:
                pass
                
        if all_dfs:
            combined = pd.concat(all_dfs, ignore_index=True)
            m = load_models()
            if 'rf_ref' in m and 'scaler_ref' in m:
                X = combined[["Temperature", "Pressure", "Vibration", "RPM", "FlowRate"]].values
                X_scaled = m['scaler_ref'].transform(X)
                preds = m['rf_ref'].predict(X_scaled)
                
                if 'le_ref' in m:
                    try:
                        combined['Status'] = m['le_ref'].inverse_transform(preds)
                    except Exception:
                        status_map = {0: 'Normal', 1: 'Warning', 2: 'Critical'}
                        combined['Status'] = [status_map.get(p, 'Normal') for p in preds]
                else:
                    status_map = {0: 'Normal', 1: 'Warning', 2: 'Critical'}
                    combined['Status'] = [status_map.get(p, 'Normal') for p in preds]
            else:
                combined['Status'] = 'Normal'
                
            combined["HealthScore"] = combined.apply(_compute_health_score, axis=1)
            combined["FailureProbability"] = combined.apply(_compute_failure_probability, axis=1)
            return combined
    except Exception as e:
        st.error(f"Error loading Excel workbook: {e}")
    return pd.DataFrame()

if data_source == "Real-Time Pipeline Excel":
    df_loaded = load_all_excel_data()
    if df_loaded.empty:
        st.sidebar.error("Could not load Excel file. Falling back to simulation data.")
        df = df_ref
    else:
        df = df_loaded
else:
    df = df_ref

if df.empty:
    st.warning("Data not available. Please run data generator.")
    st.stop()

latest_time = df['Timestamp'].max()
latest_data = df[df['Timestamp'] == latest_time]

def create_gauge(title, value, min_v, max_v, warn_v, crit_v, format=".1f"):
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
    # Header and Selectors Layout
    col_header, col_date, col_time = st.columns([2, 1, 1])
    with col_header:
        st.title("Live Equipment Monitoring")
        selected_equip = st.selectbox("Select Equipment", df['Equipment'].unique())
        
    equip_data = df[df['Equipment'] == selected_equip].sort_values('Timestamp')
    
    # Extract available dates for calendar
    available_timestamps = pd.to_datetime(equip_data['Timestamp'])
    available_dates = sorted(list(available_timestamps.dt.date.unique()))
    
    if available_dates:
        min_date = min(available_dates)
        max_date = max(available_dates)
        default_date = max_date
    else:
        from datetime import date
        min_date = date(2026, 1, 1)
        max_date = date(2026, 12, 31)
        default_date = date(2026, 6, 8)
        
    with col_date:
        selected_date = st.date_input("📅 Calendar (Select Date)", value=default_date, min_value=min_date, max_value=max_date)
        
    # Filter data for selected date
    equip_data_for_date = equip_data[pd.to_datetime(equip_data['Timestamp']).dt.date == selected_date]
    if equip_data_for_date.empty and available_dates:
        closest_date = min(available_dates, key=lambda d: abs(d - selected_date))
        st.warning(f"No data for {selected_date}. Showing closest date: {closest_date}")
        selected_date = closest_date
        equip_data_for_date = equip_data[pd.to_datetime(equip_data['Timestamp']).dt.date == selected_date]
        
    if not equip_data_for_date.empty:
        available_times = sorted(list(pd.to_datetime(equip_data_for_date['Timestamp']).dt.strftime('%H:%M:%S').unique()))
    else:
        available_times = ["00:00:00"]
        
    with col_time:
        selected_time_str = st.selectbox("⏱️ Select Timestamp", available_times, index=len(available_times)-1 if available_times else 0)
        
    # Get target record matching selected Date & Timestamp
    if not equip_data_for_date.empty:
        matching_rows = equip_data_for_date[pd.to_datetime(equip_data_for_date['Timestamp']).dt.strftime('%H:%M:%S') == selected_time_str]
        if not matching_rows.empty:
            latest_equip = matching_rows.iloc[0]
        else:
            latest_equip = equip_data_for_date.iloc[-1]
    else:
        latest_equip = equip_data.iloc[-1]
        
    latest_ts = latest_equip['Timestamp']
    if isinstance(latest_ts, pd.Timestamp):
        ts_str = latest_ts.strftime('%d-%m-%Y %H:%M:%S')
    else:
        ts_str = str(latest_ts)
        
    has_qty = 'TotalQty' in latest_equip and latest_equip['TotalQty'] is not None and not pd.isna(latest_equip['TotalQty'])
    qty_str = ""
    if has_qty:
        qty_str = f" | 📊 **Total Quantity / Cumulative Flow:** `{latest_equip['TotalQty']:.1f}`"
        
    st.markdown(f"⏱️ **Selected Telemetry Reading Timestamp:** `{ts_str}`{qty_str}")
    
    if has_qty:
        col1, col2, col3, col4 = st.columns(4)
    else:
        col1, col2, col3 = st.columns(3)
        
    with col1: st.plotly_chart(create_gauge("Temperature (°C)", latest_equip['Temperature'], 0, 200, 85, 105, ".1f"), use_container_width=True)
    with col2: st.plotly_chart(create_gauge("Flow Rate (m³/h)", latest_equip['FlowRate'], 0, 150, 80, 120, ".2f"), use_container_width=True)
    with col3: st.plotly_chart(create_gauge("Density (kg/m³)", latest_equip.get('Density', 800.0), 600, 1000, 720, 850, ".2f"), use_container_width=True)
    
    if has_qty:
        with col4:
            st.markdown(f"""
            <div class="kpi-card" style="border-left: 5px solid #00B4D8; background-color: #1a1e29; height: 180px; padding: 15px; border-radius: 8px;">
                <div style="font-size: 13px; color: #A0AEC0; font-weight: 600; text-transform: uppercase; line-height: 1.2;">Total Cumulative Flow</div>
                <div style="font-size: 32px; font-weight: 700; color: #ffffff; margin-top: 25px;">{latest_equip['TotalQty']:.1f}</div>
                <div style="font-size: 11px; color: #00CC96; margin-top: 25px;">📊 Excel Source Quantity</div>
            </div>
            """, unsafe_allow_html=True)

    metric_options = ["Temperature", "FlowRate"]
    if 'Density' in equip_data.columns and not equip_data['Density'].isna().all():
        metric_options.append("Density")
    if 'TotalQty' in equip_data.columns and not equip_data['TotalQty'].isna().all():
        metric_options.append("TotalQty")
    metric = st.selectbox("Select Metric", metric_options)
    
    fig_line = px.line(equip_data, x='Timestamp', y=metric, title=f"{metric} Trend for {selected_equip}")
    # Draw vertical indicator line at selected timestamp
    fig_line.add_vline(x=latest_ts, line_width=2, line_dash="dash", line_color="#FF4B4B")
    fig_line.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_line, use_container_width=True)

elif page == "Maintenance Analytics":
    st.title("Maintenance & Health Analytics")
    latest_health = df.loc[df.groupby('Equipment')['Timestamp'].idxmax()][['Equipment', 'HealthScore', 'FailureProbability']].sort_values('HealthScore')
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.bar(latest_health, x='HealthScore', y='Equipment', orientation='h', color='HealthScore', color_continuous_scale=['red', 'yellow', 'green'], title="Health Score (%)").update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)'), use_container_width=True)
    with col2:
        st.plotly_chart(px.bar(latest_health, x='FailureProbability', y='Equipment', orientation='h', color='FailureProbability', color_continuous_scale=['green', 'yellow', 'red'], title="Failure Probability").update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)'), use_container_width=True)


elif page == "Booster Pump Telemetry":
    # CSS injection to turn uploader into a button
    st.markdown("""
        <style>
        [data-testid="stFileUploader"] {
            max-width: 120px !important;
            padding: 0 !important;
            margin: 0 !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            border: none !important;
            padding: 0 !important;
            background: transparent !important;
            min-height: unset !important;
            height: auto !important;
            width: auto !important;
            justify-content: flex-start !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] {
            display: none !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            margin: 0 !important;
            background-color: #00B4D8 !important;
            color: white !important;
            border: 1px solid #00B4D8 !important;
            font-size: 13px !important;
            padding: 6px 16px !important;
            height: 38px !important;
            border-radius: 4px !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
            background-color: #0077B6 !important;
            border-color: #0077B6 !important;
            color: white !important;
        }
        [data-testid="stUploadedFile"] {
            padding: 2px 5px !important;
            margin-top: 5px !important;
            background-color: #1a1e29 !important;
            border: 1px solid #2d3748 !important;
            border-radius: 4px !important;
            font-size: 11px !important;
            max-width: 180px !important;
        }
        </style>
    """, unsafe_allow_html=True)

    # Top section split into compact button (left) and title (right)
    col_upload, col_title = st.columns([1, 6])
    
    with col_upload:
        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload SCADA Telemetry File", 
            type=["csv", "xlsx"],
            label_visibility="collapsed"
        )
        
    with col_title:
        st.title("Booster Pump Live Telemetry & SCADA Tracking")
        st.write("Real-time telemetry event tracking for Booster Pumps **MP-101A (MP1)** and **MP-101B (MP2)** parsed from SCADA log streams.")
        
    # Load history
    station_sheets = None
    if uploaded_file is not None:
        active_sheet = st.session_state.get('active_sheet', None)
        hist_df, sheets = parse_uploaded_file(uploaded_file, active_sheet)
        if sheets:
            station_sheets = sheets
            if active_sheet not in sheets:
                st.session_state.active_sheet = sheets[0]
                hist_df, _ = parse_uploaded_file(uploaded_file, sheets[0])
                
        if hist_df.empty:
            st.error("The uploaded file could not be parsed. Please verify the columns match expected structures.")
            st.stop()
    else:
        hist_df = load_telemetry_data()
        
    # Display sheet selector directly below uploader if Excel sheets exist in uploaded file
    if uploaded_file is not None and station_sheets:
        with col_upload:
            if 'active_sheet' not in st.session_state or st.session_state.active_sheet not in station_sheets:
                st.session_state.active_sheet = station_sheets[0]
                
            selected_sheet = st.selectbox(
                "Select Station",
                options=station_sheets,
                index=station_sheets.index(st.session_state.active_sheet),
                label_visibility="collapsed"
            )
            if selected_sheet != st.session_state.active_sheet:
                st.session_state.active_sheet = selected_sheet
                st.rerun()
                
    # Compact Ingestion Alert Status
    if uploaded_file is not None:
        if station_sheets:
            st.success(f"Ingested Station Log: {st.session_state.active_sheet} ({len(hist_df)} hourly logs)")
        else:
            st.success(f"Ingested SCADA Log: {len(hist_df)} events")
    else:
        st.info("Using system telemetry log (`MP-STS.csv`). Upload a CSV via the button at the top-left to track custom logs.")
        
    num_events = len(hist_df)
    
    # Session state for playback
    if 'sim_index' not in st.session_state:
        st.session_state.sim_index = num_events - 1 if num_events > 0 else 0
    if 'sim_playing' not in st.session_state:
        st.session_state.sim_playing = False
        
    # Boundary check to prevent index out of range when switching datasets
    if st.session_state.sim_index >= num_events or st.session_state.sim_index < 0:
        st.session_state.sim_index = num_events - 1 if num_events > 0 else 0
        
    # Controls
    col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4, col_ctrl5 = st.columns([1, 1, 1, 1, 2])
    with col_ctrl1:
        if st.session_state.sim_playing:
            if st.button("⏸️ Pause Feed", use_container_width=True):
                st.session_state.sim_playing = False
                st.rerun()
        else:
            if st.button("▶️ Play Live Feed", use_container_width=True):
                st.session_state.sim_playing = True
                st.rerun()
    with col_ctrl2:
        if st.button("⏭️ Step Forward", use_container_width=True):
            st.session_state.sim_index = min(num_events - 1, st.session_state.sim_index + 1)
            st.session_state.sim_playing = False
            st.rerun()
    with col_ctrl3:
        if st.button("⏪ Go to Start", use_container_width=True):
            st.session_state.sim_index = 0
            st.session_state.sim_playing = False
            st.rerun()
    with col_ctrl4:
        if st.button("⏩ Go to Latest", use_container_width=True):
            st.session_state.sim_index = num_events - 1
            st.session_state.sim_playing = False
            st.rerun()
    with col_ctrl5:
        sim_speed = st.slider("Update Interval (seconds)", min_value=0.1, max_value=2.0, value=0.5, step=0.1)
        
    # Progress bar and event selector
    st.slider(
        "Event Timeline Position", 
        min_value=0, 
        max_value=num_events - 1, 
        key="sim_index"
    )
    
    # Get current state snapshot
    current_event = hist_df.iloc[st.session_state.sim_index]
    
    # If playing, auto-increment index
    if st.session_state.sim_playing:
        if st.session_state.sim_index < num_events - 1:
            time.sleep(sim_speed)
            st.session_state.sim_index += 1
            st.rerun()
        else:
            st.session_state.sim_playing = False
            st.success("Telemetry log playback complete!")
            st.rerun()
            
    # Active Event Banner
    qty_html = ""
    if 'TotalQty' in current_event and current_event['TotalQty'] is not None and not pd.isna(current_event['TotalQty']):
        qty_html = f" | <strong>Total Flow / MFM Qty:</strong> {current_event['TotalQty']:.1f}"

    st.markdown(f"""
    <div style="background-color: #1a1e29; padding: 15px; border-radius: 8px; border-left: 5px solid #00B4D8; margin-bottom: 20px;">
        <div style="font-size: 11px; color: #A0AEC0; font-weight: 600; text-transform: uppercase;">Active SCADA Event ({st.session_state.sim_index + 1} of {num_events})</div>
        <div style="font-size: 18px; font-weight: 700; color: #ffffff; margin-top: 5px;">{current_event['Event Text']}</div>
        <div style="font-size: 13px; color: #A0AEC0; margin-top: 5px;">
            <strong>Timestamp:</strong> {current_event['Timestamp']}{qty_html} | 
            <strong>Object:</strong> {current_event['Object Name']} ({current_event['Description']})
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Layout for MP1 and MP2 Status Cards
    col_mp1, col_mp2 = st.columns(2)
    mp1_status = current_event.get('MP1_Status', 'STOPPED')
    mp1_avail = current_event.get('MP1_Available', 'YES')
    mp1_sucl = current_event.get('MP1_SuctionLow', 'NO')
    mp1_seal_de = current_event.get('MP1_SealFailureDE', 'NO')
    mp1_seal_nde = current_event.get('MP1_SealFailureNDE', 'NO')
    mp1_other_running = current_event.get('MP1_OtherRunning', 'NO')
    
    mp1_color = "#00CC96" if mp1_status == 'RUNNING' else "#FF4B4B" if mp1_status == 'STOPPED' else "#FFAA00"
    mp1_bg = "rgba(0, 204, 150, 0.15)" if mp1_status == 'RUNNING' else "rgba(255, 75, 75, 0.15)" if mp1_status == 'STOPPED' else "rgba(255, 170, 0, 0.15)"
    mp1_avail_color = "#00CC96" if mp1_avail == 'YES' else "#FF4B4B"
    mp1_sucl_color = "#FF4B4B" if mp1_sucl == 'YES' else "#00CC96"
    mp1_sucl_text = "⚠️ LOW SUCTION" if mp1_sucl == 'YES' else "Normal"
    
    if mp1_seal_de == 'YES' and mp1_seal_nde == 'YES':
        mp1_seal_text = "⚠️ FAILURE (DE & NDE)"
        mp1_seal_color = "#FF4B4B"
    elif mp1_seal_de == 'YES':
        mp1_seal_text = "⚠️ FAILURE (DE)"
        mp1_seal_color = "#FF4B4B"
    elif mp1_seal_nde == 'YES':
        mp1_seal_text = "⚠️ FAILURE (NDE)"
        mp1_seal_color = "#FF4B4B"
    else:
        mp1_seal_text = "Normal"
        mp1_seal_color = "#00CC96"

    # MP2 Card Logic
    mp2_status = current_event.get('MP2_Status', 'STOPPED')
    mp2_avail = current_event.get('MP2_Available', 'YES')
    mp2_sucl = current_event.get('MP2_SuctionLow', 'NO')
    mp2_seal_de = current_event.get('MP2_SealFailureDE', 'NO')
    mp2_seal_nde = current_event.get('MP2_SealFailureNDE', 'NO')
    mp2_other_running = current_event.get('MP2_OtherRunning', 'NO')
    
    mp2_color = "#00CC96" if mp2_status == 'RUNNING' else "#FF4B4B" if mp2_status == 'STOPPED' else "#FFAA00"
    mp2_bg = "rgba(0, 204, 150, 0.15)" if mp2_status == 'RUNNING' else "rgba(255, 75, 75, 0.15)" if mp2_status == 'STOPPED' else "rgba(255, 170, 0, 0.15)"
    mp2_avail_color = "#00CC96" if mp2_avail == 'YES' else "#FF4B4B"
    mp2_sucl_color = "#FF4B4B" if mp2_sucl == 'YES' else "#00CC96"
    mp2_sucl_text = "⚠️ LOW SUCTION" if mp2_sucl == 'YES' else "Normal"
    
    if mp2_seal_de == 'YES' and mp2_seal_nde == 'YES':
        mp2_seal_text = "⚠️ FAILURE (DE & NDE)"
        mp2_seal_color = "#FF4B4B"
    elif mp2_seal_de == 'YES':
        mp2_seal_text = "⚠️ FAILURE (DE)"
        mp2_seal_color = "#FF4B4B"
    elif mp2_seal_nde == 'YES':
        mp2_seal_text = "⚠️ FAILURE (NDE)"
        mp2_seal_color = "#FF4B4B"
    else:
        mp2_seal_text = "Normal"
        mp2_seal_color = "#00CC96"

    # MP3 Card Logic
    mp3_status = current_event.get('MP3_Status', 'STOPPED')
    mp3_avail = current_event.get('MP3_Available', 'YES')
    mp3_sucl = current_event.get('MP3_SuctionLow', 'NO')
    mp3_seal_de = current_event.get('MP3_SealFailureDE', 'NO')
    mp3_seal_nde = current_event.get('MP3_SealFailureNDE', 'NO')
    mp3_other_running = current_event.get('MP3_OtherRunning', 'NO')
    
    mp3_color = "#00CC96" if mp3_status == 'RUNNING' else "#FF4B4B" if mp3_status == 'STOPPED' else "#FFAA00"
    mp3_bg = "rgba(0, 204, 150, 0.15)" if mp3_status == 'RUNNING' else "rgba(255, 75, 75, 0.15)" if mp3_status == 'STOPPED' else "rgba(255, 170, 0, 0.15)"
    mp3_avail_color = "#00CC96" if mp3_avail == 'YES' else "#FF4B4B"
    mp3_sucl_color = "#FF4B4B" if mp3_sucl == 'YES' else "#00CC96"
    mp3_sucl_text = "⚠️ LOW SUCTION" if mp3_sucl == 'YES' else "Normal"
    
    if mp3_seal_de == 'YES' and mp3_seal_nde == 'YES':
        mp3_seal_text = "⚠️ FAILURE (DE & NDE)"
        mp3_seal_color = "#FF4B4B"
    elif mp3_seal_de == 'YES':
        mp3_seal_text = "⚠️ FAILURE (DE)"
        mp3_seal_color = "#FF4B4B"
    elif mp3_seal_nde == 'YES':
        mp3_seal_text = "⚠️ FAILURE (NDE)"
        mp3_seal_color = "#FF4B4B"
    else:
        mp3_seal_text = "Normal"
        mp3_seal_color = "#00CC96"

    # MP4 Card Logic
    mp4_status = current_event.get('MP4_Status', 'STOPPED')
    mp4_avail = current_event.get('MP4_Available', 'YES')
    mp4_sucl = current_event.get('MP4_SuctionLow', 'NO')
    mp4_seal_de = current_event.get('MP4_SealFailureDE', 'NO')
    mp4_seal_nde = current_event.get('MP4_SealFailureNDE', 'NO')
    mp4_other_running = current_event.get('MP4_OtherRunning', 'NO')
    
    mp4_color = "#00CC96" if mp4_status == 'RUNNING' else "#FF4B4B" if mp4_status == 'STOPPED' else "#FFAA00"
    mp4_bg = "rgba(0, 204, 150, 0.15)" if mp4_status == 'RUNNING' else "rgba(255, 75, 75, 0.15)" if mp4_status == 'STOPPED' else "rgba(255, 170, 0, 0.15)"
    mp4_avail_color = "#00CC96" if mp4_avail == 'YES' else "#FF4B4B"
    mp4_sucl_color = "#FF4B4B" if mp4_sucl == 'YES' else "#00CC96"
    mp4_sucl_text = "⚠️ LOW SUCTION" if mp4_sucl == 'YES' else "Normal"
    
    if mp4_seal_de == 'YES' and mp4_seal_nde == 'YES':
        mp4_seal_text = "⚠️ FAILURE (DE & NDE)"
        mp4_seal_color = "#FF4B4B"
    elif mp4_seal_de == 'YES':
        mp4_seal_text = "⚠️ FAILURE (DE)"
        mp4_seal_color = "#FF4B4B"
    elif mp4_seal_nde == 'YES':
        mp4_seal_text = "⚠️ FAILURE (NDE)"
        mp4_seal_color = "#FF4B4B"
    else:
        mp4_seal_text = "Normal"
        mp4_seal_color = "#00CC96"

    with col_mp1:
        st.markdown(f"""
        <div class="kpi-card" style="border-left: 5px solid {mp1_color}; background-color: #1a1e29;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                <div class="kpi-title" style="font-size: 16px; font-weight: 700; color: #FFFFFF;">MP-101A (Booster Pump 1)</div>
                <span style="background-color: {mp1_bg}; color: {mp1_color}; padding: 6px 12px; border-radius: 20px; font-size: 12px; font-weight: 700;">{mp1_status}</span>
            </div>
            <div style="margin-top: 15px; font-size: 14px;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 8px; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 6px;">
                    <span style="color: #A0AEC0;">Availability Status:</span>
                    <span style="color: {mp1_avail_color}; font-weight: 600;">{ 'AVAILABLE' if mp1_avail == 'YES' else 'UNAVAILABLE' }</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 8px; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 6px;">
                    <span style="color: #A0AEC0;">Suction Pressure:</span>
                    <span style="color: {mp1_sucl_color}; font-weight: 600;">{mp1_sucl_text}</span>
                </div>
                <div style="display: flex; justify-content: space-between; padding-bottom: 6px;">
                    <span style="color: #A0AEC0;">Mechanical Seals (DE/NDE):</span>
                    <span style="color: {mp1_seal_color}; font-weight: 600;">{mp1_seal_text}</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_mp2:
        st.markdown(f"""
        <div class="kpi-card" style="border-left: 5px solid {mp2_color}; background-color: #1a1e29;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                <div class="kpi-title" style="font-size: 16px; font-weight: 700; color: #FFFFFF;">MP-101B (Booster Pump 2)</div>
                <span style="background-color: {mp2_bg}; color: {mp2_color}; padding: 6px 12px; border-radius: 20px; font-size: 12px; font-weight: 700;">{mp2_status}</span>
            </div>
            <div style="margin-top: 15px; font-size: 14px;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 8px; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 6px;">
                    <span style="color: #A0AEC0;">Availability Status:</span>
                    <span style="color: {mp2_avail_color}; font-weight: 600;">{ 'AVAILABLE' if mp2_avail == 'YES' else 'UNAVAILABLE' }</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 8px; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 6px;">
                    <span style="color: #A0AEC0;">Suction Pressure:</span>
                    <span style="color: {mp2_sucl_color}; font-weight: 600;">{mp2_sucl_text}</span>
                </div>
                <div style="display: flex; justify-content: space-between; padding-bottom: 6px;">
                    <span style="color: #A0AEC0;">Mechanical Seals (DE/NDE):</span>
                    <span style="color: {mp2_seal_color}; font-weight: 600;">{mp2_seal_text}</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    
    # Row for auxiliary pumps (MP3 & MP4)
    st.subheader("Auxiliary Booster Pumps (MP3 & MP4)")
    col_mp3, col_mp4 = st.columns(2)
    
    with col_mp3:
        st.markdown(f"""
        <div class="kpi-card" style="border-left: 5px solid {mp3_color}; background-color: #1a1e29;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                <div class="kpi-title" style="font-size: 16px; font-weight: 700; color: #FFFFFF;">MP-101C (Booster Pump 3)</div>
                <span style="background-color: {mp3_bg}; color: {mp3_color}; padding: 6px 12px; border-radius: 20px; font-size: 12px; font-weight: 700;">{mp3_status}</span>
            </div>
            <div style="margin-top: 15px; font-size: 14px;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 8px; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 6px;">
                    <span style="color: #A0AEC0;">Availability Status:</span>
                    <span style="color: {mp3_avail_color}; font-weight: 600;">{ 'AVAILABLE' if mp3_avail == 'YES' else 'UNAVAILABLE' }</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 8px; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 6px;">
                    <span style="color: #A0AEC0;">Suction Pressure:</span>
                    <span style="color: {mp3_sucl_color}; font-weight: 600;">{mp3_sucl_text}</span>
                </div>
                <div style="display: flex; justify-content: space-between; padding-bottom: 6px;">
                    <span style="color: #A0AEC0;">Mechanical Seals (DE/NDE):</span>
                    <span style="color: {mp3_seal_color}; font-weight: 600;">{mp3_seal_text}</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_mp4:
        st.markdown(f"""
        <div class="kpi-card" style="border-left: 5px solid {mp4_color}; background-color: #1a1e29;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                <div class="kpi-title" style="font-size: 16px; font-weight: 700; color: #FFFFFF;">MP-101D (Booster Pump 4)</div>
                <span style="background-color: {mp4_bg}; color: {mp4_color}; padding: 6px 12px; border-radius: 20px; font-size: 12px; font-weight: 700;">{mp4_status}</span>
            </div>
            <div style="margin-top: 15px; font-size: 14px;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 8px; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 6px;">
                    <span style="color: #A0AEC0;">Availability Status:</span>
                    <span style="color: {mp4_avail_color}; font-weight: 600;">{ 'AVAILABLE' if mp4_avail == 'YES' else 'UNAVAILABLE' }</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 8px; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 6px;">
                    <span style="color: #A0AEC0;">Suction Pressure:</span>
                    <span style="color: {mp4_sucl_color}; font-weight: 600;">{mp4_sucl_text}</span>
                </div>
                <div style="display: flex; justify-content: space-between; padding-bottom: 6px;">
                    <span style="color: #A0AEC0;">Mechanical Seals (DE/NDE):</span>
                    <span style="color: {mp4_seal_color}; font-weight: 600;">{mp4_seal_text}</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Check for active alarms across all pumps
    active_alarms = []
    
    # Pump 1 (MP-101A)
    if mp1_sucl == 'YES':
        sucl_time = current_event.get('MP1_SuctionLow_Time') or current_event['Timestamp']
        active_alarms.append(("warning", f"⚠️ **MP-101A Suction Alarm**: Low Suction pressure detected at timestamp {sucl_time}"))
    if mp1_seal_de == 'YES':
        seal_de_time = current_event.get('MP1_SealFailureDE_Time') or current_event['Timestamp']
        active_alarms.append(("error", f"❌ **MP-101A Seal Alarm**: Drive-End Mechanical Seal Failure DE detected at timestamp {seal_de_time}!"))
    if mp1_seal_nde == 'YES':
        seal_nde_time = current_event.get('MP1_SealFailureNDE_Time') or current_event['Timestamp']
        active_alarms.append(("error", f"❌ **MP-101A Seal Alarm**: Non-Drive-End Mechanical Seal Failure NDE detected at timestamp {seal_nde_time}!"))
    if mp1_avail == 'NO':
        avail_time = current_event.get('MP1_Available_Time') or current_event['Timestamp']
        active_alarms.append(("warning", f"⚠️ **MP-101A Warning**: Pump availability marked as unavailable (OFFLINE) at timestamp {avail_time}."))
    if mp1_other_running == 'YES':
        other_run_time = current_event.get('MP1_OtherRunning_Time') or current_event['Timestamp']
        active_alarms.append(("warning", f"⚠️ **MP-101A Alarm**: Other two pumps are running simultaneously at timestamp {other_run_time}!"))
        
    # Pump 2 (MP-101B)
    if mp2_sucl == 'YES':
        sucl_time = current_event.get('MP2_SuctionLow_Time') or current_event['Timestamp']
        active_alarms.append(("warning", f"⚠️ **MP-101B Suction Alarm**: Low Suction pressure detected at timestamp {sucl_time}"))
    if mp2_seal_de == 'YES':
        seal_de_time = current_event.get('MP2_SealFailureDE_Time') or current_event['Timestamp']
        active_alarms.append(("error", f"❌ **MP-101B Seal Alarm**: Drive-End Mechanical Seal Failure DE detected at timestamp {seal_de_time}!"))
    if mp2_seal_nde == 'YES':
        seal_nde_time = current_event.get('MP2_SealFailureNDE_Time') or current_event['Timestamp']
        active_alarms.append(("error", f"❌ **MP-101B Seal Alarm**: Non-Drive-End Mechanical Seal Failure NDE detected at timestamp {seal_nde_time}!"))
    if mp2_avail == 'NO':
        avail_time = current_event.get('MP2_Available_Time') or current_event['Timestamp']
        active_alarms.append(("warning", f"⚠️ **MP-101B Warning**: Pump availability marked as unavailable (OFFLINE) at timestamp {avail_time}."))
    if mp2_other_running == 'YES':
        other_run_time = current_event.get('MP2_OtherRunning_Time') or current_event['Timestamp']
        active_alarms.append(("warning", f"⚠️ **MP-101B Alarm**: Other two pumps are running simultaneously at timestamp {other_run_time}!"))
        
    # Pump 3 (MP-101C)
    if mp3_sucl == 'YES':
        sucl_time = current_event.get('MP3_SuctionLow_Time') or current_event['Timestamp']
        active_alarms.append(("warning", f"⚠️ **MP-101C Suction Alarm**: Low Suction pressure detected at timestamp {sucl_time}"))
    if mp3_seal_de == 'YES':
        seal_de_time = current_event.get('MP3_SealFailureDE_Time') or current_event['Timestamp']
        active_alarms.append(("error", f"❌ **MP-101C Seal Alarm**: Drive-End Mechanical Seal Failure DE detected at timestamp {seal_de_time}!"))
    if mp3_seal_nde == 'YES':
        seal_nde_time = current_event.get('MP3_SealFailureNDE_Time') or current_event['Timestamp']
        active_alarms.append(("error", f"❌ **MP-101C Seal Alarm**: Non-Drive-End Mechanical Seal Failure NDE detected at timestamp {seal_nde_time}!"))
    if mp3_avail == 'NO':
        avail_time = current_event.get('MP3_Available_Time') or current_event['Timestamp']
        active_alarms.append(("warning", f"⚠️ **MP-101C Warning**: Pump availability marked as unavailable (OFFLINE) at timestamp {avail_time}."))
    if mp3_other_running == 'YES':
        other_run_time = current_event.get('MP3_OtherRunning_Time') or current_event['Timestamp']
        active_alarms.append(("warning", f"⚠️ **MP-101C Alarm**: Other two pumps are running simultaneously at timestamp {other_run_time}!"))
        
    # Pump 4 (MP-101D)
    if mp4_sucl == 'YES':
        sucl_time = current_event.get('MP4_SuctionLow_Time') or current_event['Timestamp']
        active_alarms.append(("warning", f"⚠️ **MP-101D Suction Alarm**: Low Suction pressure detected at timestamp {sucl_time}"))
    if mp4_seal_de == 'YES':
        seal_de_time = current_event.get('MP4_SealFailureDE_Time') or current_event['Timestamp']
        active_alarms.append(("error", f"❌ **MP-101D Seal Alarm**: Drive-End Mechanical Seal Failure DE detected at timestamp {seal_de_time}!"))
    if mp4_seal_nde == 'YES':
        seal_nde_time = current_event.get('MP4_SealFailureNDE_Time') or current_event['Timestamp']
        active_alarms.append(("error", f"❌ **MP-101D Seal Alarm**: Non-Drive-End Mechanical Seal Failure NDE detected at timestamp {seal_nde_time}!"))
    if mp4_avail == 'NO':
        avail_time = current_event.get('MP4_Available_Time') or current_event['Timestamp']
        active_alarms.append(("warning", f"⚠️ **MP-101D Warning**: Pump availability marked as unavailable (OFFLINE) at timestamp {avail_time}."))
    if mp4_other_running == 'YES':
        other_run_time = current_event.get('MP4_OtherRunning_Time') or current_event['Timestamp']
        active_alarms.append(("warning", f"⚠️ **MP-101D Alarm**: Other two pumps are running simultaneously at timestamp {other_run_time}!"))

    # Live updates of warning/alert notifications
    if active_alarms:
        st.markdown("---")
        st.subheader("🚨 Live Alarm Panel")
        for lvl, msg in active_alarms:
            if lvl == "error":
                st.error(msg)
            else:
                st.warning(msg)
            
    # Analytics Charts
    st.subheader("📊 Live SCADA Analytics & Timeline Trends")
    col_chart1, col_chart2 = st.columns(2)
    
    # Calculate cumulative alarms up to current index
    sub_hist = hist_df.iloc[:st.session_state.sim_index + 1]
    
    # Compute active alarms list
    alarm_counts_sum = {
        'MP1 Suction Low': int(((sub_hist['Object Name'] == '10-MP1-SUCL') & (sub_hist['Event Text'].str.contains("'YES'"))).sum()),
        'MP1 Seal Failure': int(((sub_hist['Object Name'] == '10-MP1-SLFL') & (sub_hist['Event Text'].str.contains("'YES'"))).sum()),
        'MP2 Seal Failure DE': int(((sub_hist['Object Name'] == '10-MP2-SLFL') & (sub_hist['Event Text'].str.contains("'YES'"))).sum()),
        'MP2 Seal Failure NDE': int(((sub_hist['Object Name'] == '10-MP2-SFND') & (sub_hist['Event Text'].str.contains("'YES'"))).sum()),
        'MP3 Seal Failure': int((((sub_hist['Object Name'] == '10-MP3-SLFL') | (sub_hist['Object Name'] == '10-MP3-SFND')) & (sub_hist['Event Text'].str.contains("'YES'"))).sum()),
        'MP4 Seal Failure': int((((sub_hist['Object Name'] == '10-MP4-SLFL') | (sub_hist['Object Name'] == '10-MP4-SFND')) & (sub_hist['Event Text'].str.contains("'YES'"))).sum()),
    }
    df_alarms = pd.DataFrame(list(alarm_counts_sum.items()), columns=['Alarm Type', 'Count'])
    
    fig_alarms = px.bar(
        df_alarms, 
        x='Alarm Type', 
        y='Count', 
        color='Alarm Type',
        color_discrete_map={
            'MP1 Suction Low': '#FF4B4B',
            'MP1 Seal Failure': '#FFAA00',
            'MP2 Seal Failure DE': '#FF4B4B',
            'MP2 Seal Failure NDE': '#AB63FA'
        },
        title="Cumulative SCADA Alarm Counts (Simulated Live)"
    )
    fig_alarms.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', showlegend=False, height=300)
    
    # Status timeline mapping
    status_map = {'RUNNING': 1, 'STOPPED': 0, 'INVALID': -0.5}
    sub_hist_plot = sub_hist.tail(50).copy()
    sub_hist_plot['MP1_State_Val'] = sub_hist_plot['MP1_Status'].map(status_map)
    sub_hist_plot['MP2_State_Val'] = sub_hist_plot['MP2_Status'].map(status_map)
    
    fig_timeline = go.Figure()
    fig_timeline.add_trace(go.Scatter(
        x=sub_hist_plot['Timestamp'], 
        y=sub_hist_plot['MP1_State_Val'],
        mode='lines+markers',
        name='MP-101A (MP1)',
        line=dict(color='#00CC96', width=2),
        marker=dict(size=6)
    ))
    fig_timeline.add_trace(go.Scatter(
        x=sub_hist_plot['Timestamp'], 
        y=sub_hist_plot['MP2_State_Val'],
        mode='lines+markers',
        name='MP-101B (MP2)',
        line=dict(color='#AB63FA', width=2),
        marker=dict(size=6)
    ))
    fig_timeline.update_layout(
        title="Recent Operational Transitions (Last 50 Events)",
        yaxis=dict(
            tickmode='array',
            tickvals=[1, 0, -0.5],
            ticktext=['RUNNING', 'STOPPED', 'INVALID']
        ),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=300,
        margin=dict(l=10, r=10, t=40, b=10)
    )
    
    with col_chart1:
        st.plotly_chart(fig_alarms, use_container_width=True)
    with col_chart2:
        st.plotly_chart(fig_timeline, use_container_width=True)
        
    # Live SCADA Event Feed Table
    st.subheader("📋 SCADA Live Event Stream Feed")
    start_idx = max(0, st.session_state.sim_index - 12)
    
    # Extract sub-dataframe
    log_slice = hist_df.iloc[start_idx:st.session_state.sim_index + 1].copy()
    
    # Compute active alarms for each row dynamically if not present
    if 'Active Alarms' not in log_slice.columns:
        active_list_col = []
        for _, row in log_slice.iterrows():
            active_list = []
            for p in ['MP1', 'MP2', 'MP3', 'MP4']:
                if row.get(f'{p}_SuctionLow') == 'YES': active_list.append(f"{p} Low Suction")
                if row.get(f'{p}_SealFailureDE') == 'YES': active_list.append(f"{p} DE Seal Fail")
                if row.get(f'{p}_SealFailureNDE') == 'YES': active_list.append(f"{p} NDE Seal Fail")
                if row.get(f'{p}_Available') == 'NO': active_list.append(f"{p} Offline")
                if row.get(f'{p}_OtherRunning') == 'YES': active_list.append(f"{p} Simultaneous Run")
            active_list_col.append(", ".join(active_list) if active_list else "None")
        log_slice['Active Alarms'] = active_list_col
        
    # Build list of columns to display
    display_cols = ['Timestamp', 'Object Name', 'Event Text']
    for p in ['MP1', 'MP2', 'MP3', 'MP4']:
        status_col = f'{p}_Status'
        if status_col in log_slice.columns:
            display_cols.append(status_col)
    display_cols.append('Active Alarms')
    
    log_slice_display = log_slice[display_cols].iloc[::-1]  # Newest first
    st.dataframe(log_slice_display, use_container_width=True, hide_index=True)



