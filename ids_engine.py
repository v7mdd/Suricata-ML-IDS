import os
import sys
import time
import json
import joblib
import numpy as np
import xgboost as xgb

# Configuration Paths
MODEL_PATH = "suricata_xgb_model.joblib"
SCALER_PATH = "suricata_scaler.pkl"
LOG_PATH = "/var/log/suricata/eve.json"

# Mapping from XGBoost numeric predictions back to string labels
LABEL_MAP = {
    0: "benign",
    1: "PortScan",
    2: "Infiltration",
    3: "SSH-Patator",
    4: "Heartbleed",
    5: "DDoS-LOIT",
}

def tail_file(filename):
    """
    Generator function to tail a file in real-time.
    """
    while not os.path.exists(filename):
        time.sleep(1)

    with open(filename, 'r') as f:
        f.seek(0, os.SEEK_END)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.1)
                continue
            yield line

def extract_features(event, expected_length):
    """
    Extract basic metrics from Suricata and pad with 0.0 to match the 
    expected feature length of the model (Padding Method).
    """
    features = []
    
    # 1. Destination Port
    features.append(float(event.get('dest_port', 0)))
    
    # 2. Flow Duration / Age (converted to ms)
    age_seconds = event.get('flow', {}).get('age', 0)
    features.append(float(age_seconds * 1000.0))
    
    # 3. Packets to Server
    features.append(float(event.get('flow', {}).get('pkts_toserver', 0)))
    
    # 4. Packets to Client
    features.append(float(event.get('flow', {}).get('pkts_toclient', 0)))
    
    # 5. Bytes to Server
    features.append(float(event.get('flow', {}).get('bytes_toserver', 0)))
    
    # 6. Bytes to Client
    features.append(float(event.get('flow', {}).get('bytes_toclient', 0)))
    
    # Pad the remaining features with 0.0 to prevent shape mismatch errors
    while len(features) < expected_length:
        features.append(0.0)
        
    return features

def main():
    print("=" * 60)
    print("  Suricata ML - Real-Time IDS Engine")
    print("=" * 60)
    
    if not os.path.exists(MODEL_PATH):
        print(f"[-] Error: Model file '{MODEL_PATH}' not found!")
        sys.exit(1)
        
    if not os.path.exists(SCALER_PATH):
        print(f"[-] Error: Scaler file '{SCALER_PATH}' not found!")
        sys.exit(1)
        
    print(f"[*] Loading XGBoost model from {MODEL_PATH}...")
    try:
        model = joblib.load(MODEL_PATH)
        print("[+] Model loaded successfully.")
    except Exception as e:
        print(f"[-] Failed to load model: {e}")
        sys.exit(1)
        
    print(f"[*] Loading Scaler from {SCALER_PATH}...")
    try:
        scaler = joblib.load(SCALER_PATH)
        print("[+] Scaler loaded successfully.")
    except Exception as e:
        print(f"[-] Failed to load scaler: {e}")
        sys.exit(1)
        
    # Get the expected number of features from the XGBoost model
    expected_len = model.n_features_in_
    print(f"[*] Model expects {expected_len} features per event.")
        
    print(f"[*] Tailing log file: {LOG_PATH}")
    print("[*] Engine running. Waiting for flow events...")
    print("=" * 60)
    
    for line in tail_file(LOG_PATH):
        try:
            event = json.loads(line.strip())
        except json.JSONDecodeError:
            continue
            
        if event.get("event_type") != "flow":
            continue
            
        try:
            # Extract basic features and pad up to expected_len
            raw_features = extract_features(event, expected_len)
            
            # Scale features
            scaled_features = scaler.transform([raw_features])
            
            # Predict
            prediction_array = model.predict(scaled_features)
            prediction = prediction_array[0]
            
            # Alert mechanism
            if prediction != 0:
                timestamp = event.get('timestamp', 'UNKNOWN')
                src_ip = event.get('src_ip', 'UNKNOWN')
                dest_ip = event.get('dest_ip', 'UNKNOWN')
                dest_port = event.get('dest_port', 'UNKNOWN')
                attack_class = LABEL_MAP.get(prediction, f"Unknown Attack ({prediction})")
                
                alert_msg = (
                    f"\n[!!!] MALICIOUS TRAFFIC DETECTED [!!!]\n"
                    f"    Time   : {timestamp}\n"
                    f"    Source : {src_ip}\n"
                    f"    Target : {dest_ip}:{dest_port}\n"
                    f"    Attack : {attack_class}\n"
                    f"============================================================"
                )
                print(alert_msg)
                
        except Exception as e:
            # Kill the silent error by actually printing it
            print(f"[-] Pipeline Error: {e}")
            continue

if __name__ == "__main__":
    main()
