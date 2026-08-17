"""
=============================================================================
Random Forest Classifier - Training Pipeline
=============================================================================
Dataset : ml_ready_dataset.parquet  (from EDA pipeline)
Model   : RandomForestClassifier (scikit-learn)
Output  : suricata_rf_model.joblib

Handles the extreme class imbalance in CIC-IDS2017 via class_weight="balanced"
and stratified train/test splitting.

Run:
    python train_model.py
=============================================================================
"""

import sys
import time
import json
import traceback
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# -- paths ----------------------------------------------------------------
BASE_DIR    = Path(__file__).resolve().parent
INPUT_FILE  = BASE_DIR / "ml_ready_dataset.parquet"
MODEL_FILE  = BASE_DIR / "suricata_rf_model.joblib"
REPORT_DIR  = BASE_DIR / "training_report"

REPORT_DIR.mkdir(exist_ok=True)

# -- label mapping (from EDA pipeline) ------------------------------------
LABEL_MAP = {
    0: "benign",
    1: "PortScan",
    2: "Infiltration",
    3: "SSH-Patator",
    4: "Heartbleed",
    5: "DDoS-LOIT",
}

# -- target column ---------------------------------------------------------
# The EDA pipeline produces 'attack_label' (multi-class 0-5) and
# 'is_attack' (binary 0/1).  We train on the multi-class target so the
# model can distinguish individual attack types.
TARGET_COL = "attack_label"
BINARY_COL = "is_attack"


def fmt_time(seconds):
    """Format seconds into human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}m {secs:.1f}s"


def print_header(title):
    print(f"\n{'='*72}")
    print(f"  {title}")
    print(f"{'='*72}")


# =========================================================================
#   PHASE 1 - LOAD DATA
# =========================================================================
def load_data():
    print_header("PHASE 1 - Loading Dataset")
    t0 = time.time()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}\n"
            f"Run eda_and_prepare.py first to generate it."
        )

    df = pd.read_parquet(INPUT_FILE, engine="pyarrow")
    elapsed = time.time() - t0

    print(f"  File     : {INPUT_FILE.name}")
    print(f"  Shape    : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"  Memory   : {df.memory_usage(deep=True).sum() / 1e9:.2f} GB")
    print(f"  Load time: {fmt_time(elapsed)}")

    # Verify target column exists
    if TARGET_COL not in df.columns:
        raise KeyError(
            f"Target column '{TARGET_COL}' not found in dataset.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    # Separate features and target
    target_cols = [TARGET_COL, BINARY_COL]
    feature_cols = [c for c in df.columns if c not in target_cols]

    X = df[feature_cols]
    y = df[TARGET_COL]

    print(f"\n  Features : {len(feature_cols)}")
    print(f"  Target   : {TARGET_COL}")
    print(f"\n  Class distribution:")
    for label_id, count in y.value_counts().sort_index().items():
        name = LABEL_MAP.get(label_id, f"class_{label_id}")
        pct = count / len(y) * 100
        print(f"    {label_id} ({name:15s}) -> {count:>10,}  ({pct:5.2f}%)")

    return X, y, feature_cols


# =========================================================================
#   PHASE 2 - TRAIN/TEST SPLIT
# =========================================================================
def split_data(X, y):
    print_header("PHASE 2 - Train/Test Split (80/20, Stratified)")
    t0 = time.time()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y,  # preserves class distribution across split
    )

    elapsed = time.time() - t0

    print(f"  Train set: {X_train.shape[0]:,} rows ({X_train.shape[0]/len(X)*100:.1f}%)")
    print(f"  Test set : {X_test.shape[0]:,} rows ({X_test.shape[0]/len(X)*100:.1f}%)")
    print(f"  Split time: {fmt_time(elapsed)}")

    # Verify stratification
    print(f"\n  Stratification check (% per class):")
    print(f"  {'Class':15s}  {'Train %':>8s}  {'Test %':>8s}  {'Overall %':>10s}")
    print(f"  {'-'*50}")
    for label_id in sorted(y.unique()):
        name = LABEL_MAP.get(label_id, f"class_{label_id}")
        train_pct = (y_train == label_id).mean() * 100
        test_pct  = (y_test == label_id).mean() * 100
        total_pct = (y == label_id).mean() * 100
        print(f"  {name:15s}  {train_pct:7.2f}%  {test_pct:7.2f}%  {total_pct:9.2f}%")

    return X_train, X_test, y_train, y_test


# =========================================================================
#   PHASE 3 - TRAIN MODEL
# =========================================================================
def train_model(X_train, y_train):
    print_header("PHASE 3 - Training Random Forest Classifier")

    # Model hyperparameters
    params = {
        "n_estimators": 200,
        "max_depth": 30,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced",  # handles extreme class imbalance
        "n_jobs": -1,               # use all CPU cores
        "random_state": 42,
        "verbose": 1,
    }

    print(f"\n  Hyperparameters:")
    for k, v in params.items():
        print(f"    {k:25s} = {v}")

    clf = RandomForestClassifier(**params)

    print(f"\n  Training on {X_train.shape[0]:,} samples with {X_train.shape[1]} features ...")
    print(f"  Using all available CPU cores (n_jobs=-1)")
    print(f"  Using class_weight='balanced' to handle class imbalance\n")

    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    print(f"\n  Training complete!")
    print(f"  Training time: {fmt_time(train_time)}")
    print(f"  Number of trees: {clf.n_estimators}")
    print(f"  Max tree depth : {clf.max_depth}")

    return clf, train_time, params


# =========================================================================
#   PHASE 4 - EVALUATE MODEL
# =========================================================================
def evaluate_model(clf, X_test, y_test, feature_cols):
    print_header("PHASE 4 - Model Evaluation")
    t0 = time.time()

    # Predictions
    print("  Generating predictions on test set ...")
    y_pred = clf.predict(X_test)
    eval_time = time.time() - t0

    print(f"  Prediction time: {fmt_time(eval_time)}")
    print(f"  Test samples   : {len(y_test):,}")

    # -- Overall metrics --------------------------------------------------
    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    macro_precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_test, y_pred, average="macro", zero_division=0)

    print(f"\n  --- Overall Metrics ---")
    print(f"  Accuracy          : {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print(f"  Macro F1-Score    : {macro_f1:.4f}")
    print(f"  Weighted F1-Score : {weighted_f1:.4f}")
    print(f"  Macro Precision   : {macro_precision:.4f}")
    print(f"  Macro Recall      : {macro_recall:.4f}")

    # -- Classification Report --------------------------------------------
    target_names = [LABEL_MAP.get(i, f"class_{i}") for i in sorted(y_test.unique())]
    report_str = classification_report(
        y_test, y_pred,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_test, y_pred,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    print(f"\n  --- Classification Report (per-class) ---")
    print(report_str)

    # -- Confusion Matrix -------------------------------------------------
    cm = confusion_matrix(y_test, y_pred)
    print(f"  --- Confusion Matrix ---")
    print(f"  (rows = actual, columns = predicted)\n")

    # Header
    header = "  {:15s}".format("")
    for name in target_names:
        header += f" {name:>12s}"
    print(header)
    print(f"  {'-' * (15 + 13 * len(target_names))}")

    # Rows
    for i, name in enumerate(target_names):
        row = f"  {name:15s}"
        for j in range(len(target_names)):
            row += f" {cm[i, j]:>12,}"
        # Add row accuracy
        row_total = cm[i].sum()
        row_correct = cm[i, i]
        row_acc = row_correct / row_total * 100 if row_total > 0 else 0
        row += f"  | {row_acc:.1f}%"
        print(row)

    # -- Feature Importance -----------------------------------------------
    print(f"\n  --- Top 20 Most Important Features ---")
    importances = clf.feature_importances_
    feat_imp = pd.Series(importances, index=feature_cols).sort_values(ascending=False)

    for i, (feat, imp) in enumerate(feat_imp.head(20).items(), 1):
        bar = "#" * int(imp * 200)
        print(f"  {i:3d}. {feat:45s} {imp:.4f}  {bar}")

    # -- Save detailed report ---------------------------------------------
    report_data = {
        "timestamp": datetime.now().isoformat(),
        "dataset": str(INPUT_FILE.name),
        "test_samples": int(len(y_test)),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "training_time_seconds": None,  # filled later
        "evaluation_time_seconds": float(eval_time),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "feature_importance_top20": {
            str(k): float(v) for k, v in feat_imp.head(20).items()
        },
        "label_map": {str(k): v for k, v in LABEL_MAP.items()},
    }

    return y_pred, eval_time, report_data, feat_imp


# =========================================================================
#   PHASE 5 - SAVE MODEL
# =========================================================================
def save_model(clf, feature_cols, params, report_data, train_time):
    print_header("PHASE 5 - Saving Model & Artifacts")
    t0 = time.time()

    # Save the model with metadata
    model_artifact = {
        "model": clf,
        "feature_columns": feature_cols,
        "label_map": LABEL_MAP,
        "hyperparameters": params,
        "training_timestamp": datetime.now().isoformat(),
        "dataset": str(INPUT_FILE.name),
        "scikit_learn_version": None,
    }

    # Get sklearn version
    try:
        import sklearn
        model_artifact["scikit_learn_version"] = sklearn.__version__
    except Exception:
        pass

    joblib.dump(model_artifact, MODEL_FILE, compress=3)
    model_size_mb = MODEL_FILE.stat().st_size / 1e6

    print(f"  Model saved : {MODEL_FILE.name}  ({model_size_mb:.1f} MB)")
    print(f"  Compression : level 3 (zlib)")

    # Save training report as JSON
    report_data["training_time_seconds"] = float(train_time)
    report_file = REPORT_DIR / "training_report.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, default=str)
    print(f"  Report saved: {report_file.name}")

    # Save feature importance as CSV
    feat_imp_file = REPORT_DIR / "feature_importance.csv"
    feat_imp_df = pd.DataFrame({
        "feature": report_data["feature_importance_top20"].keys(),
        "importance": report_data["feature_importance_top20"].values(),
    })
    feat_imp_df.to_csv(feat_imp_file, index=False)
    print(f"  Feature imp : {feat_imp_file.name}")

    save_time = time.time() - t0
    print(f"  Save time   : {fmt_time(save_time)}")

    return model_size_mb


# =========================================================================
#   PHASE 6 - GENERATE VISUALIZATIONS
# =========================================================================
def generate_plots(y_test, y_pred, feat_imp):
    print_header("PHASE 6 - Generating Visualizations")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
        import seaborn as sns
        sns.set_theme(style="whitegrid", font_scale=1.1)
    except ImportError:
        print("  [SKIP] matplotlib/seaborn not available, skipping plots")
        return

    target_names = [LABEL_MAP.get(i, f"class_{i}") for i in sorted(np.unique(np.concatenate([y_test.unique(), np.unique(y_pred)])))]

    # -- Confusion Matrix Heatmap -----------------------------------------
    cm = confusion_matrix(y_test, y_pred)
    # Normalize by row (actual class) for better visualization
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names,
                ax=axes[0], linewidths=0.5)
    axes[0].set_title("Confusion Matrix (Raw Counts)", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Actual")
    axes[0].set_xlabel("Predicted")

    # Normalized (%)
    sns.heatmap(cm_norm, annot=True, fmt=".1%", cmap="YlOrRd",
                xticklabels=target_names, yticklabels=target_names,
                ax=axes[1], linewidths=0.5, vmin=0, vmax=1)
    axes[1].set_title("Confusion Matrix (Normalized %)", fontsize=14, fontweight="bold")
    axes[1].set_ylabel("Actual")
    axes[1].set_xlabel("Predicted")

    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print("  [OK] Confusion matrix heatmap saved")

    # -- Feature Importance Bar Chart -------------------------------------
    top_n = min(25, len(feat_imp))
    top_feats = feat_imp.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))
    bars = ax.barh(top_feats.index[::-1], top_feats.values[::-1], color=colors)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importances (Random Forest)", fontsize=14, fontweight="bold")

    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{w:.4f}", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(REPORT_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)
    print("  [OK] Feature importance chart saved")

    # -- Per-Class F1 Score Bar Chart -------------------------------------
    report = classification_report(y_test, y_pred, target_names=target_names,
                                    output_dict=True, zero_division=0)
    class_names = [n for n in target_names if n in report]
    f1_scores = [report[n]["f1-score"] for n in class_names]
    precisions = [report[n]["precision"] for n in class_names]
    recalls = [report[n]["recall"] for n in class_names]

    x = np.arange(len(class_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, precisions, width, label="Precision", color="#42a5f5")
    ax.bar(x, recalls, width, label="Recall", color="#66bb6a")
    ax.bar(x + width, f1_scores, width, label="F1-Score", color="#ef5350")

    ax.set_xlabel("Attack Type")
    ax.set_ylabel("Score")
    ax.set_title("Per-Class Precision / Recall / F1-Score", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.3)

    for i, (p, r, f) in enumerate(zip(precisions, recalls, f1_scores)):
        ax.text(i - width, p + 0.02, f"{p:.2f}", ha="center", fontsize=8)
        ax.text(i, r + 0.02, f"{r:.2f}", ha="center", fontsize=8)
        ax.text(i + width, f + 0.02, f"{f:.2f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(REPORT_DIR / "per_class_metrics.png", dpi=150)
    plt.close(fig)
    print("  [OK] Per-class metrics chart saved")


# =========================================================================
#   MAIN
# =========================================================================
def main():
    print("=" * 72)
    print("  Suricata ML  -  Random Forest Training Pipeline")
    print("=" * 72)
    print(f"  Started: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  Model  : RandomForestClassifier (scikit-learn)")
    print(f"  Target : {TARGET_COL} (multi-class: 6 classes)")
    print("=" * 72)

    pipeline_start = time.time()

    try:
        # Phase 1: Load
        X, y, feature_cols = load_data()

        # Phase 2: Split
        X_train, X_test, y_train, y_test = split_data(X, y)

        # Free memory - we no longer need the full X, y
        del X, y

        # Phase 3: Train
        clf, train_time, params = train_model(X_train, y_train)

        # Free training data memory
        del X_train, y_train

        # Phase 4: Evaluate
        y_pred, eval_time, report_data, feat_imp = evaluate_model(
            clf, X_test, y_test, feature_cols
        )

        # Phase 5: Save
        model_size = save_model(clf, feature_cols, params, report_data, train_time)

        # Phase 6: Plots
        generate_plots(y_test, y_pred, feat_imp)

        # Final summary
        pipeline_time = time.time() - pipeline_start
        print_header("PIPELINE COMPLETE")
        print(f"  Total pipeline time : {fmt_time(pipeline_time)}")
        print(f"    - Data loading    : included in total")
        print(f"    - Training        : {fmt_time(train_time)}")
        print(f"    - Evaluation      : {fmt_time(eval_time)}")
        print(f"")
        print(f"  Model file          : {MODEL_FILE.name} ({model_size:.1f} MB)")
        print(f"  Accuracy            : {report_data['accuracy']*100:.2f}%")
        print(f"  Macro F1            : {report_data['macro_f1']:.4f}")
        print(f"  Weighted F1         : {report_data['weighted_f1']:.4f}")
        print(f"")
        print(f"  Reports saved to    : {REPORT_DIR}/")
        print(f"    - training_report.json")
        print(f"    - confusion_matrix.png")
        print(f"    - feature_importance.png / .csv")
        print(f"    - per_class_metrics.png")
        print(f"")
        print(f"  To load the model later:")
        print(f"    import joblib")
        print(f"    artifact = joblib.load('{MODEL_FILE.name}')")
        print(f"    model = artifact['model']")
        print(f"    predictions = model.predict(X_new)")
        print(f"")
        print("=" * 72)

    except FileNotFoundError as e:
        print(f"\n  [ERROR] {e}")
        sys.exit(1)
    except KeyError as e:
        print(f"\n  [ERROR] Column error: {e}")
        sys.exit(1)
    except MemoryError:
        print("\n  [ERROR] Out of memory!")
        print("  Try reducing n_estimators or max_depth in the hyperparameters.")
        sys.exit(1)
    except Exception as e:
        print(f"\n  [ERROR] Unexpected error: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
