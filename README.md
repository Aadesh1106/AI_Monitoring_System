# AI-Driven Predictive Monitoring Dashboard for Smart Refinery Operations

## 1. Project Overview
This project is a software-based intelligent monitoring system for refinery operations. It simulates industrial sensor data, performs AI-based anomaly detection and predictive analysis, and visualizes operational insights through an interactive Streamlit dashboard. 

The project supports:
- AI-driven digital transformation
- Predictive maintenance
- Smart refinery monitoring
- Industrial analytics

## 2. Core Modules

### Module 1: Synthetic Industrial Data Generator
- Generates 6000+ rows of realistic refinery equipment operational data.
- Simulates Temperature, Pressure, Vibration, RPM, Flow Rate, and Equipment Status.
- Outputs a dataset with `Normal`, `Warning`, and `Critical` conditions to `data/refinery_data.csv`.

### Module 2: AI/ML Predictive Analysis Engine
- Analyzes operational data to detect anomalies and predict equipment status.
- Implements Random Forest and Isolation Forest classifiers.
- Calculates Equipment Health Scores and Failure Probabilities.

### Module 3: Smart Monitoring Dashboard
- Built with Streamlit and Plotly.
- Features:
  - **Live Monitoring Panel**: Gauges and charts for current parameters.
  - **AI Alert Panel**: Real-time warnings for anomalous readings.
  - **Equipment Health Score**: Percentage-based health metrics per machine.
  - **Anomaly Visualization**: Graphical representation of detected abnormalities.
  - **KPI Metrics**: Overall plant health, efficiency, and critical event tracking.

## 3. System Architecture Visualization

```mermaid
graph TD
    A[Refinery Operational Data] -->|Generation & Collection| B(Data Processing Layer)
    B -->|Feature Engineering| C{AI/ML Prediction Engine}
    C -->|Isolation Forest| D[Anomaly Detection System]
    C -->|Random Forest| E[Status Prediction]
    D --> F[Dashboard Visualization]
    E --> F
    F -->|Alerts & Health Scores| G[Maintenance Decision Support]
```

## 4. Setup and Installation

### Prerequisites
- Python 3.9+
- pip

### Installation Steps
1. Clone the repository or navigate to the project directory.
2. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Generate the synthetic dataset:
   ```bash
   python scripts/data_generator.py
   ```
4. Train the Machine Learning models:
   ```bash
   python scripts/train_model.py
   ```
5. Launch the Streamlit Dashboard:
   ```bash
   streamlit run dashboard/app.py
   ```

## 5. Technology Stack
- **Programming Language**: Python
- **Data Analysis**: Pandas, NumPy
- **Machine Learning**: Scikit-learn, XGBoost
- **Dashboard Application**: Streamlit
- **Data Visualization**: Plotly
- **Dataset Format**: CSV

## 6. Future Scope
- Real-time IoT hardware integration.
- Digital twin simulation capabilities.
- Cloud deployment (AWS/Azure/GCP).
- Live refinery data integration via OPC-UA/MQTT.
- AI copilots/chatbots for plant operators.
