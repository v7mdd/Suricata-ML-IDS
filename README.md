# Enhancing Suricata IDS using Machine Learning for Anomaly Detection

## Overview
This project enhances the Suricata Intrusion Detection System (IDS) by integrating it with a Machine Learning pipeline for real-time anomaly detection. It uses the CIC-IDS2017 dataset to train models (XGBoost and Random Forest) to classify network flows as either benign or malicious (e.g., PortScan, DDoS, Infiltration, Heartbleed).

## Group Members
- Akhridi Ahmed
- Lebied Abdessamad
- Aghrouch Badr
- El Azizi Charaf Eddine

## Project Architecture
The project is divided into three main phases:
1. **Exploratory Data Analysis (EDA) & Preparation**: Cleaning the 15.8 million row CIC-IDS2017 dataset, handling extreme class imbalances (95% benign traffic), and extracting 70 key network flow features.
2. **Model Training**: 
   - Training a GPU-accelerated **XGBoost Classifier** to detect malicious flows, achieving near 100% recall on specific attack vectors.
   - Training a **Random Forest Classifier** as an alternative architecture to balance precision and recall.
3. **Real-Time IDS Engine**: A Python daemon (`ids_engine.py`) designed for an Ubuntu Server VM that tails Suricata's `eve.json` logs in real-time, extracts features on the fly, and uses the trained ML model to generate high-visibility alerts for malicious traffic.

## Repository Contents & Usage

### 1. Data Preparation
- `eda_and_prepare.py`: Analyzes and cleans the raw CIC-IDS2017 dataset (`all_days_features.parquet`), generating a 550MB `ml_ready_dataset.parquet` file and an `eda_report/` directory containing visualizations.
- `generate_scaler.py`: Fits a `StandardScaler` to the training data and saves it as `suricata_scaler.pkl` for real-time inference normalization.

### 2. Model Training
- `train_xgb_model.py`: Trains an XGBoost model natively on the GPU utilizing the `compute_sample_weight` function to handle class imbalances. Saves the model to `suricata_xgb_model.joblib`.
- `train_model.py`: Trains a Random Forest Classifier on the CPU.

### 3. Real-Time Deployment (Ubuntu VM)
- `ids_engine.py`: The production daemon. Run this alongside Suricata on your Ubuntu Server. It tails `/var/log/suricata/eve.json`, applies the `suricata_scaler.pkl`, and feeds the flow data into `suricata_xgb_model.joblib`. 
  ```bash
  sudo python3 ids_engine.py
  ```

### 4. Reporting
- `create_docx_report.py`: Programmatically generates a comprehensive `.docx` project report combining the EDA visualizations and training metrics.
- `Suricata_ML_Project_Report.docx`: The final generated project report containing our methodology and analysis.

## Requirements
- Python 3.8+
- Suricata (for real-time deployment)
- Python Packages: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `joblib`, `python-docx`, `pyarrow`
  ```bash
  pip install pandas numpy scikit-learn xgboost joblib python-docx pyarrow
  ```

## Disclaimer
The dataset files (`.parquet`) are very large (>300MB) and have been excluded from this repository to comply with GitHub's file size limits. You must download the CIC-IDS2017 dataset separately to run the training pipelines from scratch.
