import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

def train_refinery_models():
    print("\n" + "="*50)
    print("[INFO] TRAINING REFINERY MODELS")
    print("="*50)
    data_path = os.path.join(DATA_DIR, "refinery_data.csv")
    df = pd.read_csv(data_path)
    
    le = LabelEncoder()
    df['Status_Encoded'] = le.fit_transform(df['Status'])
    
    features = ['Temperature', 'Pressure', 'Vibration', 'RPM', 'FlowRate']
    X = df[features]
    y = df['Status_Encoded']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    iso = IsolationForest(contamination=0.1, random_state=42)
    iso.fit(X_scaled)
    
    models = {
        'rf_refinery.pkl': rf,
        'iso_refinery.pkl': iso,
        'scaler_refinery.pkl': scaler,
        'le_refinery.pkl': le
    }
    
    for name, model in models.items():
        with open(os.path.join(MODEL_DIR, name), 'wb') as f:
            pickle.dump(model, f)
    print("[SUCCESS] Refinery models saved!")

def train_tidal_models():
    print("\n" + "="*50)
    print("[INFO] TRAINING TIDAL MODELS")
    print("="*50)
    data_path = os.path.join(DATA_DIR, "tidal_data.csv")
    df = pd.read_csv(data_path)
    
    le = LabelEncoder()
    df['Status_Encoded'] = le.fit_transform(df['Status'])
    df['Pump_Status_Num'] = df['Pump_Status'].map({'ON': 1, 'OFF': 0})
    
    features = ['Tide_Level_m', 'Rainfall_mm', 'Water_Level_m', 'Pump_Load_A', 'Temperature_C', 'Hour', 'Pump_Status_Num']
    X = df[features]
    y = df['Status_Encoded']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    xgb.fit(X_train, y_train)
    
    iso = IsolationForest(contamination=0.1, random_state=42)
    iso.fit(X_scaled)
    
    models = {
        'rf_tidal.pkl': rf,
        'xgb_tidal.pkl': xgb,
        'iso_tidal.pkl': iso,
        'scaler_tidal.pkl': scaler,
        'le_tidal.pkl': le
    }
    
    for name, model in models.items():
        with open(os.path.join(MODEL_DIR, name), 'wb') as f:
            pickle.dump(model, f)
    print("[SUCCESS] Tidal models saved!")

if __name__ == "__main__":
    train_refinery_models()
    train_tidal_models()
    print("\n[SUCCESS] Unified Model Training Complete!")
