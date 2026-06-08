# Project Report: AI-Driven Predictive Monitoring Dashboard for Smart Refinery Operations

---

## 1. Executive Summary
The "AI-Driven Predictive Monitoring Dashboard" is an innovative software-based platform designed to facilitate digital transformation within refinery operations. By simulating realistic industrial sensor data and applying advanced Machine Learning (ML) techniques, the system detects anomalies and predicts equipment failures before they occur. The interactive Streamlit dashboard provides plant operators with real-time insights, transitioning the maintenance strategy from reactive to predictive, thereby reducing downtime and increasing operational efficiency.

## 2. Problem Statement
Traditional refinery monitoring systems rely heavily on reactive maintenance protocols and manual observation. This approach often results in:
*   Unexpected equipment failures and catastrophic breakdowns.
*   Increased operational downtime and financial losses.
*   Delayed response times to critical maintenance requirements.
*   Sub-optimal resource utilization and reduced overall plant efficiency.

There is a critical need for an intelligent, automated system capable of continuously monitoring operational parameters and autonomously identifying potential issues.

## 3. Project Objectives & Scope
**Objectives:**
*   Develop an intelligent monitoring system capable of simulating continuous industrial sensor data streams.
*   Implement AI-based anomaly detection algorithms to identify abnormal operating conditions.
*   Develop predictive models to estimate equipment failure probabilities and health scores.
*   Design and deploy an interactive, user-friendly dashboard for real-time visualization of operational insights.

**Scope:**
This project focuses strictly on the software and analytics domain. It assumes data is already collected via existing SCADA/DCS infrastructures. The implementation encompasses the AI analytics layer, the monitoring layer, and the dashboard visualization layer, excluding physical IoT hardware integration.

## 4. System Architecture
The system follows a streamlined data-to-decision pipeline:

1.  **Refinery Operational Data Layer:** Generation of synthetic sensor metrics (Temperature, Pressure, Vibration, RPM, Flow Rate).
2.  **Data Processing Layer:** Standardization and encoding of raw data streams.
3.  **AI/ML Prediction Engine:** Execution of trained models (Random Forest, XGBoost) for status classification.
4.  **Anomaly Detection System:** Unsupervised learning (Isolation Forest) for outlier identification.
5.  **Dashboard Visualization:** A Streamlit interface displaying real-time metrics, historical trends, and AI alerts.
6.  **Maintenance Decision Support:** Actionable insights prompting scheduled or immediate maintenance.

## 5. Implementation Details

### 5.1 Module 1: Synthetic Industrial Data Generator (`data_generator.py`)
To simulate a real-world environment, a robust data generator was developed to produce over 6,000 rows of operational data for various equipment types (Pumps, Compressors, Turbines, Heat Exchangers, Reactors). 
*   **Parameters Tracked:** Temperature (°C), Pressure (PSI), Vibration (mm/s), RPM, Flow Rate.
*   **Conditions:** Data points are probabilistically assigned statuses: Normal (~70%), Warning (~20%), and Critical (~10%).
*   **Engineered Features:** A baseline Equipment Health Score (0-100%) and Failure Probability (0.0-1.0) were derived algorithmically based on deviation from optimal operating thresholds.

### 5.2 Module 2: AI/ML Predictive Analysis Engine (`train_model.py`)
The predictive engine utilizes multiple machine learning paradigms:
*   **Random Forest & XGBoost Classifiers:** Trained using historical data to predict the operational status (`Normal`, `Warning`, `Critical`). These models achieved high accuracy by learning the non-linear relationships between the multi-sensor inputs and the equipment status.
*   **Isolation Forest:** Employed for unsupervised anomaly detection. This algorithm isolates observations by randomly selecting a feature and a split value. Anomalies (outliers) are detected faster as they require fewer splits to be isolated.
*   **Data Pipeline:** Includes standard scaling for numerical features and label encoding for categorical targets, serialized using `pickle` for real-time inference.

### 5.3 Module 3: Smart Monitoring Dashboard (`app.py`)
Developed using Streamlit and Plotly, the dashboard serves as the command center:
*   **Overview Page:** Displays high-level KPIs (Average Health, Critical Events, Efficiency) and system status distributions over time.
*   **Equipment Monitoring:** Provides granular, live-gauge views of specific machinery alongside historical line-chart trends.
*   **AI Insights:** Visualizes the Isolation Forest anomaly scatter plots and provides an automated "AI Alert Panel" for immediate notifications regarding high-risk parameters.
*   **Maintenance Analytics:** Ranks equipment by health score and failure probability, outputting explicit maintenance recommendations (e.g., "IMMEDIATE MAINTENANCE REQUIRED").

## 6. Technology Stack
*   **Language:** Python 3.x
*   **Data Manipulation:** Pandas, NumPy
*   **Machine Learning:** Scikit-learn, XGBoost
*   **Web Framework:** Streamlit
*   **Data Visualization:** Plotly
*   **Storage:** CSV (Local File System)

## 7. Expected Outcomes & Business Value
*   **Predictive Maintenance Demonstration:** Successfully showcases how AI can anticipate failures, moving away from reactive strategies.
*   **Downtime Reduction:** By alerting operators to 'Warning' states before they become 'Critical', the system theoretically minimizes unexpected plant halts.
*   **Digital Transformation:** Serves as a foundational prototype for modernizing legacy refinery monitoring infrastructures.

## 8. Future Enhancements
To evolve this prototype into a production-ready enterprise solution, the following enhancements are recommended:
1.  **Real-Time IoT Integration:** Connect the platform to live MQTT streams or historians (e.g., OSIsoft PI) rather than static CSV generation.
2.  **Digital Twin Implementation:** Create 3D visual representations of the equipment that change color/state based on the AI telemetry.
3.  **Cloud Deployment & Scalability:** Migrate the architecture to AWS or Azure, utilizing managed database services (PostgreSQL/TimescaleDB) and containerization (Docker/Kubernetes).
4.  **Generative AI Copilot:** Integrate an LLM (Large Language Model) to allow operators to query the data via natural language (e.g., "Which pumps need maintenance this week?").

## 9. Conclusion
The AI-Driven Predictive Monitoring Dashboard successfully fulfills all project requirements, providing a comprehensive, interactive simulation of a modern, smart refinery. The integration of robust ML algorithms with an intuitive UI proves the viability and immense value of predictive analytics in industrial operations.
