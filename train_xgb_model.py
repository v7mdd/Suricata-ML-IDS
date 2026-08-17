import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "ml_ready_dataset.parquet"
MODEL_FILE = BASE_DIR / "suricata_xgb_model.joblib"

def main():
    print("=" * 72)
    print("  Suricata ML  -  XGBoost GPU Training Pipeline (RTX 4060)")
    print("=" * 72)

    # 1. Load Data
    t0 = time.time()
    print(f"\n[1/6] Loading dataset {INPUT_FILE.name}...")
    df = pd.read_parquet(INPUT_FILE, engine="pyarrow")
    
    # Handle the target column name (the EDA script generated 'attack_label', 
    # but we check for 'Label_Encoded' as requested)
    target = "Label_Encoded" if "Label_Encoded" in df.columns else "attack_label"
    
    if target not in df.columns:
        print(f"Error: Target column '{target}' not found in dataset!")
        sys.exit(1)
        
    # Drop other target representations to avoid data leakage
    drop_cols = [target]
    if "is_attack" in df.columns:
        drop_cols.append("is_attack")
        
    feature_cols = [c for c in df.columns if c not in drop_cols]
    
    X = df[feature_cols]
    y = df[target]
    
    load_time = time.time() - t0
    print(f"      -> Loaded {len(df):,} rows and {len(feature_cols)} features in {load_time:.2f}s.")
    
    # 2. Split Data
    t0 = time.time()
    print("\n[2/6] Splitting data (80/20 stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    split_time = time.time() - t0
    print(f"      -> Train shape: {X_train.shape[0]:,} rows")
    print(f"      -> Test shape : {X_test.shape[0]:,} rows")
    print(f"      -> Split completed in {split_time:.2f}s.")
    
    # Free up memory immediately
    del df, X, y
    
    # 4. Compute Sample Weights for Imbalance
    t0 = time.time()
    print("\n[3/6] Computing sample weights for extreme class imbalance...")
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
    weight_time = time.time() - t0
    print(f"      -> Weights computed in {weight_time:.2f}s.")
    
    # 3. Instantiate XGBClassifier for GPU
    print("\n[4/6] Initializing XGBClassifier for GPU...")
    print("      -> Parameters: tree_method='hist', device='cuda'")
    clf = xgb.XGBClassifier(
        tree_method="hist",
        device="cuda",
        n_estimators=200,      # Number of boosting rounds
        max_depth=6,           # Max depth of a tree
        learning_rate=0.1,
        random_state=42,
        verbosity=1            # Print warnings and info
    )
    
    # Train
    t0 = time.time()
    print("\n[5/6] Training model on RTX 4060 GPU...")
    # Pass sample weights to fit() method to handle multiclass imbalance
    clf.fit(X_train, y_train, sample_weight=sample_weights)
    train_time = time.time() - t0
    print(f"      -> Training completed in {train_time:.2f}s.")
    
    # 5. Evaluate
    t0 = time.time()
    print("\n[6/6] Evaluating model on test set...")
    y_pred = clf.predict(X_test)
    eval_time = time.time() - t0
    print(f"      -> Evaluation completed in {eval_time:.2f}s.")
    
    print("\n" + "=" * 50)
    print("  CLASSIFICATION REPORT")
    print("=" * 50)
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))
    
    print("\n" + "=" * 50)
    print("  CONFUSION MATRIX")
    print("=" * 50)
    print(confusion_matrix(y_test, y_pred))
    
    # 6. Save Model
    t0 = time.time()
    print(f"\nSaving model to {MODEL_FILE.name}...")
    joblib.dump(clf, MODEL_FILE, compress=3)
    save_time = time.time() - t0
    print(f"      -> Saved in {save_time:.2f}s. Size: {MODEL_FILE.stat().st_size / 1e6:.1f} MB")
    
    # 7. Time Metrics
    print("\n" + "=" * 50)
    print("  TIME METRICS SUMMARY")
    print("=" * 50)
    print(f"  Data Loading    : {load_time:7.2f} s")
    print(f"  Data Split      : {split_time:7.2f} s")
    print(f"  Compute Weights : {weight_time:7.2f} s")
    print(f"  GPU Training    : {train_time:7.2f} s")
    print(f"  GPU Evaluation  : {eval_time:7.2f} s")
    print(f"  Model Saving    : {save_time:7.2f} s")
    print("-" * 50)
    print(f"  Total Time      : {load_time+split_time+weight_time+train_time+eval_time+save_time:7.2f} s")
    print("=" * 50)

if __name__ == "__main__":
    main()
