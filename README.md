# Smart Refinery OS — AI-Driven Predictive Monitoring Dashboard
> **Unified Intelligence Platform for Pipeline Operations & Predictive Maintenance**

An enterprise-grade, real-time industrial analytics dashboard designed to monitor refinery sensor telemetry, parse pipeline log spreadsheets, and compute predictive machine health metrics.

---

## Table of Contents
1. [Overview](#1-overview)
2. [Problem Statement](#2-problem-statement)
3. [Key Features](#3-key-features)
4. [Architecture](#4-architecture)
5. [Technology Stack](#5-technology-stack)
6. [Quick Start](#6-quick-start)
7. [Project Structure](#7-project-structure)
8. [UI Components & Calculation Logic](#8-ui-components--calculation-logic)
9. [Development](#9-development)
10. [License](#10-license)

---

## 1. Overview
**Smart Refinery OS** is a data-driven monitoring platform designed for refinery operators and logistics planners. It integrates live SCADA log files (`MP-STS.csv`) and pipeline operating spreadsheets (`HPCL_MPSPL_DAY_TEMPLATES_2026-06-08_17-33-00.xlsx`) into a unified interface, providing real-time telemetry analysis and predictive maintenance alerts.

### What Problem Does it Solve?
* **Manual Log Interpretation**: Replaces scanning through large raw SCADA logs or cross-referencing multiple separate worksheets with a single unified workspace.
* **Lack of Predictive Insights**: Computes instantaneous equipment health scores and failure probabilities using Random Forest and Isolation Forest classifiers.
* **Timeline Disconnect**: Features an interactive calendar date and timestamp selector that aligns gauge sensors with historical trendlines.

---

## 2. Problem Statement
Refinery telemetry is typically distributed across fragmented formats, including SCADA CSV event dumps and daily operational Excel workbooks.
The goal of this platform is to:
1. **Unify Data Sources**: Seamlessly toggle between simulated refinery data streams and real-time Excel pipeline data.
2. **Track Sensor Health**: Dynamically display **Temperature**, **Flow Rate**, and **Density** sensor readings.
3. **Optimize Decision Support**: Calculate operational metrics and highlight critical alarms in real time.

---

## 3. Key Features
* **Dual Data Modes**:
  * *Simulated Mode*: Uses pre-generated historical telemetry files.
  * *Real-Time Excel Mode*: Parses live sheets (such as `TROMBAY #1`, `LONI`, etc.) in real time.
* **Interactive Date/Time Navigation**:
  * *📅 Calendar Date Input*: Restricts selections to the boundaries of the loaded telemetry.
  * *⏱️ Select Timestamp Dropdown*: Dynamically filters telemetry readings for the selected date.
  * *Red Dashed Reference Line*: Automatically plots a vertical indicator line on historical charts matching the selected timestamp.
* **Dynamic Plotly Gauges**:
  * Precision D3.js decimal rounding (1 decimal place for Temperature, 2 decimal places for Flow Rate and Density).
  * Color-coded range steps (Green = Normal, Orange = Warning, Red = Critical thresholds).
* **Comprehensive Analytics**:
  * *Average Plant Health*: Weighted operational index.
  * *Critical Events Counter*: Counts active alarm and warning thresholds.
  * *Operational Efficiency*: Tracks pipeline capacity utilization.

---

## 4. Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                 Frontend View (Streamlit UI)                │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   Refinery   │  │  Equipment   │  │   Booster    │     │
│  │   Overview   │  │  Monitoring  │  │  Telemetry   │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────────────────────────────────────────────────┐
                          ↕ 
┌─────────────────────────────────────────────────────────────┐
│                 Data Processing Layer                       │
│  ┌────────────────────────────────────────────────────┐    │
│  │             Excel & SCADA Log Parser               │    │
│  │  • DD-MM-YYYY Date Parsing (dayfirst alignment)     │    │
│  │  • Series extraction for duplicate column headers  │    │
│  │  • Sensor mapping (Temp, Flow Rate, Density, Qty)  │    │
│  └────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
                          ↕
┌─────────────────────────────────────────────────────────────┐
│                 Predictive Analysis Engine                  │
│  ┌────────────────────────────────────────────────────┐    │
│  │               AI / ML Model Services               │    │
│  │  • Random Forest (Equipment Status Classification)  │    │
│  │  • Isolation Forest (Anomaly Outlier Detection)     │    │
│  │  • Health Score & Failure Probability Formulas      │    │
│  └────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

---

## 5. Technology Stack
* **Dashboard & UI**: Streamlit, Plotly, GFM HTML
* **Data Processing**: Pandas, NumPy, OpenPyXL
* **Machine Learning**: Scikit-Learn

---

## 6. Quick Start
### Prerequisites
* Python 3.9+
* pip package manager

### Setup Instructions
1. **Clone the Repository**:
   ```bash
   git clone https://github.com/Aadesh1106/AI_Monitoring_System.git
   cd AI_Monitoring_System
   ```
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Generate Synthetic Data**:
   ```bash
   python scripts/data_generator.py
   ```
4. **Train AI Models**:
   ```bash
   python scripts/train_model.py
   ```
5. **Run the Streamlit App**:
   ```bash
   streamlit run dashboard/app.py
   ```
   Open `http://localhost:8501` to access the dashboard.

---

## 7. Project Structure
```
AI_Monitoring_System/
├── dashboard/
│   └── app.py                  # Streamlit application logic
├── data/
│   └── refinery_data.csv       # Normalized telemetry output
├── scripts/
│   ├── data_generator.py       # Simulates pipeline sensor streams
│   └── train_model.py          # Trains ML classification models
├── models/                     # Saved model binaries (random_forest.pkl, etc.)
├── MP-STS.csv                  # SCADA telemetry event logs
├── HPCL_MPSPL_DAY_TEMPLATES_... # Production Excel spreadsheet templates
└── README.md                   # This file
```

---

## 8. UI Components & Calculation Logic

### 1. Avg Plant Health
* **Formula**: `df["HealthScore"].mean()`
* **Underlying Logic**: For each sensor row, a weighted health score is calculated:
  * *Temperature*: Drops $1.5\%$ per degree over $70^\circ\text{C}$.
  * *Pressure*: Drops $1.2\%$ per PSI over $110\text{ PSI}$.
  * *Vibration*: Drops $80\%$ per mm/s.
  * *Weighted Health Score*:
    $$\text{Health Score} = 0.25 \times \text{Temp} + 0.25 \times \text{Pressure} + 0.20 \times \text{Vibration} + 0.15 \times \text{RPM} + 0.15 \times \text{Flow}$$

### 2. Critical Events
* **Formula**: `len(df[df["Status"] == "Critical"])`
* **Underlying Logic**: Tracks the count of records that entered a `"Critical"` state (e.g. Temperature $> 100^\circ\text{C}$ or active digital SCADA alarm states like low suction).

### 3. Operational Efficiency
* **Formula**: `(df["FlowRate"] / 60 * 100).mean()`
* **Underlying Logic**: Evaluates actual flow rate utilization relative to the pipeline design capacity benchmark ($60\text{ m}^3\text{/h}$).

---

## 9. Development
* **Date Parsing**: Features an Indian/UK-style `dayfirst=True` parameter that ensures `08-06-2026` resolves to **June 8th** instead of August 6th.
* **Series Safeguard**: Column parser detects if duplicate Excel headers return a Pandas Series and safely retrieves the first record to prevent rendering failures.

---

## 10. License
Licensed under the **MIT License**.
