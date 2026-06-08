import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import requests

# Seed for reproducibility
np.random.seed(42)

# ==========================================
# 1. REFINERY DATA GENERATOR
# ==========================================
EQUIPMENT_LIST = [
    # Headquarters / Main Pumping Station
    "Trombay-HQ", 
    # Major Stations
    "Trombay-BOPY", "Vashi", "Vashi-BOPL", "Khopoli", 
    "Talegaon", "Loni-RT-DT", "Hazarwadi", "Pakini-Receiving",
    # 12 Minor Stations
    "Minor-Station-01", "Minor-Station-02", "Minor-Station-03", 
    "Minor-Station-04", "Minor-Station-05", "Minor-Station-06",
    "Minor-Station-07", "Minor-Station-08", "Minor-Station-09",
    "Minor-Station-10", "Minor-Station-11", "Minor-Station-12"
]

PARAM_PROFILES = {
    "Normal": {"Temperature": (60, 85), "Pressure": (100, 130), "Vibration": (0.05, 0.35), "RPM": (2800, 3200), "FlowRate": (40, 60)},
    "Warning": {"Temperature": (85, 105), "Pressure": (130, 155), "Vibration": (0.35, 0.75), "RPM": (2500, 2800), "FlowRate": (25, 40)},
    "Critical": {"Temperature": (105, 140), "Pressure": (155, 200), "Vibration": (0.75, 1.5), "RPM": (1800, 2500), "FlowRate": (10, 25)},
}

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

def generate_refinery_dataset(num_rows=6000):
    print(f"[INFO] Generating {num_rows} rows of realistic refinery data...")
    num_equipments = len(EQUIPMENT_LIST)
    timestamps_count = num_rows // num_equipments
    
    start_time = datetime(2026, 1, 1, 0, 0, 0)
    timestamps = [start_time + timedelta(hours=1 * i) for i in range(timestamps_count)]

    records = []
    
    # Initialize state for each equipment in the pipeline
    eq_states = {}
    for eq in EQUIPMENT_LIST:
        eq_states[eq] = {
            "temp": np.random.uniform(*PARAM_PROFILES["Normal"]["Temperature"]),
            "pres": np.random.uniform(*PARAM_PROFILES["Normal"]["Pressure"]),
            "vib": np.random.uniform(*PARAM_PROFILES["Normal"]["Vibration"]),
            "rpm": np.random.uniform(*PARAM_PROFILES["Normal"]["RPM"]),
            "flow": np.random.uniform(*PARAM_PROFILES["Normal"]["FlowRate"]),
            "anomaly_start": timestamps_count + 1,
            "anomaly_duration": 0
        }
        if np.random.random() < 0.6:
            eq_states[eq]["anomaly_start"] = np.random.randint(int(timestamps_count * 0.1), int(timestamps_count * 0.8))
            eq_states[eq]["anomaly_duration"] = np.random.randint(20, 100)

    # Simulate flow sequentially through the pipeline at each timestamp
    for i, ts in enumerate(timestamps):
        upstream_flow = None
        
        for eq in EQUIPMENT_LIST:
            state = eq_states[eq]
            
            # Determine base equipment health based on its own timeline
            current_state = "Normal"
            if state["anomaly_start"] <= i < state["anomaly_start"] + state["anomaly_duration"]:
                if i > state["anomaly_start"] + state["anomaly_duration"] * 0.7:
                    current_state = "Critical"
                else:
                    current_state = "Warning"
            
            profile = PARAM_PROFILES[current_state]
            
            # Natural baseline updates
            state["temp"] += ((profile["Temperature"][0] + profile["Temperature"][1]) / 2 - state["temp"]) * 0.2 + np.random.normal(0, 1.5)
            state["pres"] += ((profile["Pressure"][0] + profile["Pressure"][1]) / 2 - state["pres"]) * 0.2 + np.random.normal(0, 2.5)
            state["vib"] += ((profile["Vibration"][0] + profile["Vibration"][1]) / 2 - state["vib"]) * 0.2 + np.random.normal(0, 0.05)
            state["rpm"] += ((profile["RPM"][0] + profile["RPM"][1]) / 2 - state["rpm"]) * 0.2 + np.random.normal(0, 25)
            
            natural_flow = state["flow"] + ((profile["FlowRate"][0] + profile["FlowRate"][1]) / 2 - state["flow"]) * 0.2 + np.random.normal(0, 1.0)
            
            # --- Pipeline Cascade Logic ---
            # "checks whether it can send or not then it sends that to the next station"
            if upstream_flow is not None:
                # If the upstream flow is restricted, downstream cannot receive more than that
                actual_flow = min(natural_flow, upstream_flow)
                
                # If upstream dropped significantly (e.g. Critical flow), this downstream unit starves
                if upstream_flow < PARAM_PROFILES["Warning"]["FlowRate"][1]: 
                    if current_state == "Normal":
                        current_state = "Warning" # Secondary failure due to upstream issue
                    state["pres"] -= 2.0  # Pressure drop due to lack of product
                    state["vib"] += 0.05  # Slight vibration (cavitation from dry pumping)
                
                state["flow"] = actual_flow
            else:
                # Headquarters (Trombay) sets the initial flow
                state["flow"] = natural_flow
                
            temp_spike = state["temp"] + np.random.uniform(10, 30) if np.random.random() < 0.02 else state["temp"]
            vib_spike = state["vib"] + np.random.uniform(0.3, 0.8) if np.random.random() < 0.02 else state["vib"]

            records.append({
                "Timestamp": ts,
                "Equipment": eq,
                "Temperature": round(max(temp_spike, 0), 2),
                "Pressure": round(max(state["pres"], 0), 2),
                "Vibration": round(max(vib_spike, 0), 4),
                "RPM": max(int(state["rpm"]), 0),
                "FlowRate": round(max(state["flow"], 0), 2),
                "Status": current_state,
            })
            
            # Pass this equipment's final flow to the next station downstream
            upstream_flow = state["flow"]

    df = pd.DataFrame(records)
    df = df.sort_values(by="Timestamp").reset_index(drop=True)
    df["HealthScore"] = df.apply(_compute_health_score, axis=1)
    df["FailureProbability"] = df.apply(_compute_failure_probability, axis=1)
    return df



def save_dataset(df, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"[INFO] Dataset saved to {filepath} | Shape: {df.shape}")

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    
    df_refinery = generate_refinery_dataset(6000)
    save_dataset(df_refinery, os.path.join(data_dir, "refinery_data.csv"))
    print("\n[SUCCESS] Data Generation Complete!")
