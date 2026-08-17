import time
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

def main():
    print("=" * 50)
    print("  Generating StandardScaler for Suricata ML")
    print("=" * 50)
    
    t0 = time.time()
    
    print("[1/3] Loading dataset...")
    df = pd.read_parquet("ml_ready_dataset.parquet", engine="pyarrow")
    
    # Identify and drop target columns
    drop_cols = []
    if "Label_Encoded" in df.columns: drop_cols.append("Label_Encoded")
    if "attack_label" in df.columns: drop_cols.append("attack_label")
    if "is_attack" in df.columns: drop_cols.append("is_attack")
        
    X = df.drop(columns=drop_cols)
    print(f"      -> Loaded {len(X):,} rows and {X.shape[1]} features.")
    
    print("[2/3] Fitting StandardScaler...")
    scaler = StandardScaler()
    scaler.fit(X)
    
    print("[3/3] Saving scaler...")
    joblib.dump(scaler, "suricata_scaler.pkl", compress=3)
    
    elapsed = time.time() - t0
    print(f"      -> Saved to 'suricata_scaler.pkl' in {elapsed:.2f} seconds.")
    print("=" * 50)

if __name__ == "__main__":
    main()
