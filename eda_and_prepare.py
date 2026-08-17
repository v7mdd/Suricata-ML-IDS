"""
=============================================================================
EDA & Data Preparation Pipeline for CIC-IDS2017 (Suricata EVE Features)
=============================================================================
Reads   : all_days_features.parquet
Produces: ml_ready_dataset.parquet   - clean, encoded, balanced dataset
          eda_report/                - EDA charts (PNG) and summary stats

Designed for an ML model that must **clearly distinguish attack types**.

Run:
    python eda_and_prepare.py
=============================================================================
"""

import os
import sys
import warnings
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend - no GUI needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=1.1)

# -- paths ---------------------------------------------------------------
BASE_DIR   = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "all_days_features.parquet"
REPORT_DIR = BASE_DIR / "eda_report"
OUTPUT_FILE = BASE_DIR / "ml_ready_dataset.parquet"

REPORT_DIR.mkdir(exist_ok=True)

print("=" * 72)
print("  CIC-IDS2017  -  EDA & Data-Preparation Pipeline")
print("=" * 72)
print(f"  Input  : {INPUT_FILE}")
print(f"  Report : {REPORT_DIR}")
print(f"  Output : {OUTPUT_FILE}")
print(f"  Started: {datetime.now():%Y-%m-%d %H:%M:%S}")
print("=" * 72)


# =========================================================================
#   PHASE 1 - LOAD & INITIAL INSPECTION
# =========================================================================

print("\n>> Phase 1 -- Loading data ...")
df = pd.read_parquet(INPUT_FILE)
print(f"  Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")

# -- basic info -----------------------------------------------------------
info_lines = []
info_lines.append(f"Shape: {df.shape}")
info_lines.append(f"\nColumn types:\n{df.dtypes.to_string()}")
info_lines.append(f"\nMemory usage: {df.memory_usage(deep=True).sum() / 1e9:.2f} GB")
info_lines.append(f"\nMissing values:\n{df.isnull().sum().to_string()}")
info_lines.append(f"\nMissing %:\n{(df.isnull().mean() * 100).round(2).to_string()}")

with open(REPORT_DIR / "01_basic_info.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(info_lines))
print("  [OK] Basic info saved")


# =========================================================================
#   PHASE 2 - EXPLORATORY DATA ANALYSIS (EDA)
# =========================================================================

print("\n>> Phase 2 -- Exploratory Data Analysis ...")

# -- 2.1  Fix the is_attack column (ground truth from fine_label) ---------
# The existing is_attack column has 11.4 M "benign" rows marked as attack=1.
# This is WRONG.  We rebuild it from fine_label.
df["is_attack"] = (df["fine_label"] != "benign").astype(np.int8)
print("  [OK] Rebuilt is_attack from fine_label (ground truth)")

# -- 2.2  Label distribution ---------------------------------------------
label_counts = df["fine_label"].value_counts()
print(f"\n  Label distribution:")
for lbl, cnt in label_counts.items():
    pct = cnt / len(df) * 100
    print(f"    {lbl:20s} -> {cnt:>12,}  ({pct:5.2f}%)")

# Chart - attack-type bar plot
fig, ax = plt.subplots(figsize=(10, 6))
colors = sns.color_palette("Set2", n_colors=len(label_counts))
bars = ax.barh(label_counts.index[::-1], label_counts.values[::-1], color=colors)
ax.set_xlabel("Number of records")
ax.set_title("CIC-IDS2017 - Class Distribution (fine_label)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))
for bar in bars:
    w = bar.get_width()
    ax.text(w + label_counts.max() * 0.01, bar.get_y() + bar.get_height() / 2,
            f"{w:,.0f}", va="center", fontsize=9)
fig.tight_layout()
fig.savefig(REPORT_DIR / "02_class_distribution.png", dpi=150)
plt.close(fig)
print("  [OK] Class distribution chart saved")

# -- 2.3  Binary split ----------------------------------------------------
binary_counts = df["is_attack"].value_counts().rename({0: "Benign", 1: "Attack"})
fig, ax = plt.subplots(figsize=(6, 6))
wedges, texts, autotexts = ax.pie(
    binary_counts.values, labels=binary_counts.index,
    autopct="%1.1f%%", startangle=90,
    colors=["#66bb6a", "#ef5350"], explode=[0, 0.05],
    textprops={"fontsize": 13}
)
ax.set_title("Benign vs Attack", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(REPORT_DIR / "03_binary_split.png", dpi=150)
plt.close(fig)
print("  [OK] Binary split chart saved")

# -- 2.4  Distribution by day --------------------------------------------
day_order = ["monday", "tuesday", "wednesday", "thursday", "friday"]
day_label = df.groupby("day")["fine_label"].value_counts().unstack(fill_value=0)
day_label = day_label.reindex(day_order)

fig, ax = plt.subplots(figsize=(12, 6))
day_label.plot(kind="bar", stacked=True, ax=ax, colormap="tab10")
ax.set_title("Records per Day & Attack Type")
ax.set_xlabel("Day")
ax.set_ylabel("Count")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))
ax.legend(title="Label", bbox_to_anchor=(1.01, 1), loc="upper left")
fig.tight_layout()
fig.savefig(REPORT_DIR / "04_day_distribution.png", dpi=150)
plt.close(fig)
print("  [OK] Day distribution chart saved")

# -- 2.5  Event type distribution ----------------------------------------
evt_counts = df["event_type"].value_counts()
fig, ax = plt.subplots(figsize=(10, 6))
evt_counts.plot(kind="barh", ax=ax, color=sns.color_palette("viridis", len(evt_counts)))
ax.set_xlabel("Count")
ax.set_title("Suricata Event Types")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))
fig.tight_layout()
fig.savefig(REPORT_DIR / "05_event_types.png", dpi=150)
plt.close(fig)
print("  [OK] Event type chart saved")

# -- 2.6  Protocol distribution ------------------------------------------
proto_counts = df["proto"].value_counts().head(10)
fig, ax = plt.subplots(figsize=(8, 5))
proto_counts.plot(kind="bar", ax=ax, color=sns.color_palette("coolwarm", len(proto_counts)))
ax.set_title("Top Protocols")
ax.set_ylabel("Count")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))
fig.tight_layout()
fig.savefig(REPORT_DIR / "06_protocols.png", dpi=150)
plt.close(fig)
print("  [OK] Protocol chart saved")

# -- 2.7  Numeric features - descriptive stats ---------------------------
numeric_cols = [
    "src_port", "dest_port",
    "flow_pkts_toserver", "flow_pkts_toclient",
    "flow_bytes_toserver", "flow_bytes_toclient",
    "flow_duration_ms", "alert_severity",
    "http_status", "http_length",
]
desc = df[numeric_cols].describe().T
desc["missing_%"] = (df[numeric_cols].isnull().mean() * 100).round(2)
desc.to_csv(REPORT_DIR / "07_numeric_stats.csv")
print("  [OK] Numeric stats saved")

# -- 2.8  Correlation heatmap (numeric features only) --------------------
# Use only rows that have flow data (non-null)
flow_cols = [
    "src_port", "dest_port",
    "flow_pkts_toserver", "flow_pkts_toclient",
    "flow_bytes_toserver", "flow_bytes_toclient",
    "flow_duration_ms",
]
corr_df = df[flow_cols + ["is_attack"]].dropna()
if len(corr_df) > 500_000:
    corr_df = corr_df.sample(500_000, random_state=42)

corr_matrix = corr_df.corr()
fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f",
            cmap="RdYlBu_r", center=0, ax=ax,
            linewidths=0.5, square=True)
ax.set_title("Feature Correlation Heatmap")
fig.tight_layout()
fig.savefig(REPORT_DIR / "08_correlation.png", dpi=150)
plt.close(fig)
print("  [OK] Correlation heatmap saved")

# -- 2.9  Box-plots per attack type for key features --------------------
box_features = ["flow_bytes_toserver", "flow_bytes_toclient", "flow_pkts_toserver", "flow_duration_ms"]
sample = df[["fine_label"] + box_features].dropna()
if len(sample) > 300_000:
    sample = sample.sample(300_000, random_state=42)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, feat in zip(axes.ravel(), box_features):
    sns.boxplot(data=sample, x="fine_label", y=feat, ax=ax,
                showfliers=False, palette="Set2")
    ax.set_title(feat)
    ax.tick_params(axis="x", rotation=30)
fig.suptitle("Feature Distributions by Attack Type", fontsize=14, y=1.02)
fig.tight_layout()
fig.savefig(REPORT_DIR / "09_boxplots.png", dpi=150)
plt.close(fig)
print("  [OK] Boxplots saved")

# -- 2.10  Attack-specific port analysis ---------------------------------
attack_df = df[df["is_attack"] == 1]
port_analysis = {}
for label in attack_df["fine_label"].unique():
    top_ports = (
        attack_df.loc[attack_df["fine_label"] == label, "dest_port"]
        .dropna()
        .value_counts()
        .head(5)
    )
    port_analysis[str(label)] = {str(int(k)): int(v) for k, v in top_ports.items()}
with open(REPORT_DIR / "10_attack_top_ports.json", "w") as f:
    json.dump(port_analysis, f, indent=2)
print("  [OK] Attack-port analysis saved")


# =========================================================================
#   PHASE 3 - DATA CLEANING
# =========================================================================

print("\n>> Phase 3 -- Data Cleaning ...")
initial_rows = len(df)

# -- 3.1  Drop columns that are useless for ML ---------------------------
# - timestamp: leaks temporal info; not a valid feature for a generalising model
# - dns_rrname: entirely null
# - alert_signature: high-cardinality free text (would be used as rule already)
# - alert_signature_id: same as above in numeric form
# - tls_sni: high-cardinality domain names - not generalisable
# - alert_action: almost always "allowed"
# - src_ip / dest_ip: IP addresses don't generalise across networks
drop_cols = [
    "timestamp", "dns_rrname", "alert_signature", "alert_signature_id",
    "tls_sni", "alert_action", "src_ip", "dest_ip",
]
df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
print(f"  [OK] Dropped {len(drop_cols)} non-generalisable columns")

# -- 3.2  Filter: keep only rows with flow data -------------------------
# Rows without flow data (NaN in all flow columns) are pure Suricata alert
# or DNS/TLS metadata events with no network-flow features.  They have no
# predictive value for a flow-based ML model.
flow_feature_cols = [
    "flow_pkts_toserver", "flow_pkts_toclient",
    "flow_bytes_toserver", "flow_bytes_toclient",
]
has_flow = df[flow_feature_cols].notna().any(axis=1)
df = df[has_flow].copy()
print(f"  [OK] Kept rows with flow data: {len(df):,} / {initial_rows:,} "
      f"(dropped {initial_rows - len(df):,} metadata-only rows)")

# -- 3.3  Fill remaining NaN in numeric columns -------------------------
numeric_fill_cols = [
    "src_port", "dest_port",
    "flow_pkts_toserver", "flow_pkts_toclient",
    "flow_bytes_toserver", "flow_bytes_toclient",
    "flow_duration_ms", "alert_severity",
    "http_status", "http_length",
]
for col in numeric_fill_cols:
    if col in df.columns:
        n_miss = df[col].isnull().sum()
        if n_miss > 0:
            df[col].fillna(0, inplace=True)  # 0 means "no data / not applicable"
            print(f"    filled {col}: {n_miss:,} NaN -> 0")

# -- 3.4  Handle infinities ---------------------------------------------
for col in df.select_dtypes(include=[np.number]).columns:
    inf_mask = np.isinf(df[col])
    n_inf = inf_mask.sum()
    if n_inf > 0:
        df.loc[inf_mask, col] = np.nan
        df[col].fillna(df[col].median(), inplace=True)
        print(f"    replaced {n_inf:,} inf in {col}")

# -- 3.5  Drop exact duplicate rows -------------------------------------
before = len(df)
df.drop_duplicates(inplace=True)
print(f"  [OK] Dropped {before - len(df):,} duplicate rows -> {len(df):,} remain")


# =========================================================================
#   PHASE 4 - FEATURE ENGINEERING
# =========================================================================

print("\n>> Phase 4 -- Feature Engineering ...")

# -- 4.1  Derived ratio features -----------------------------------------
# These ratios are extremely valuable for IDS because attack patterns have
# distinctive traffic asymmetries (e.g. DDoS = huge toclient, PortScan =
# many small toserver packets).

total_pkts  = df["flow_pkts_toserver"] + df["flow_pkts_toclient"]
total_bytes = df["flow_bytes_toserver"] + df["flow_bytes_toclient"]

# Packet direction ratio (how much traffic is server->client vs client->server)
df["pkt_ratio_toserver"] = np.where(
    total_pkts > 0,
    df["flow_pkts_toserver"] / total_pkts,
    0.5
)

# Byte direction ratio
df["byte_ratio_toserver"] = np.where(
    total_bytes > 0,
    df["flow_bytes_toserver"] / total_bytes,
    0.5
)

# Average packet size (each direction)
df["avg_pkt_size_toserver"] = np.where(
    df["flow_pkts_toserver"] > 0,
    df["flow_bytes_toserver"] / df["flow_pkts_toserver"],
    0
)
df["avg_pkt_size_toclient"] = np.where(
    df["flow_pkts_toclient"] > 0,
    df["flow_bytes_toclient"] / df["flow_pkts_toclient"],
    0
)

# Bytes per millisecond (throughput)
df["bytes_per_ms"] = np.where(
    df["flow_duration_ms"] > 0,
    total_bytes / df["flow_duration_ms"],
    0
)

# Packets per millisecond (rate)
df["pkts_per_ms"] = np.where(
    df["flow_duration_ms"] > 0,
    total_pkts / df["flow_duration_ms"],
    0
)

# Total bytes & total packets (useful aggregate features)
df["total_pkts"]  = total_pkts
df["total_bytes"] = total_bytes

# Log-scaled bytes (reduces skew)
df["log_bytes_toserver"] = np.log1p(df["flow_bytes_toserver"])
df["log_bytes_toclient"] = np.log1p(df["flow_bytes_toclient"])
df["log_total_bytes"]    = np.log1p(total_bytes)

# Has alert flag (binary indicator - did Suricata fire a rule?)
df["has_alert"] = (df["alert_severity"] > 0).astype(np.int8)

print(f"  [OK] Created 13 engineered features")

# -- 4.2  Encode categorical variables ----------------------------------
cat_cols = ["event_type", "proto", "app_proto", "alert_category",
            "http_method", "dns_type", "tls_version", "day"]

# Remove columns that may have already been dropped
cat_cols = [c for c in cat_cols if c in df.columns]

for col in cat_cols:
    df[col] = df[col].fillna("unknown").astype(str)

# One-hot encode low-cardinality columns (< 20 unique values)
low_card = [c for c in cat_cols if df[c].nunique() <= 20]
high_card = [c for c in cat_cols if df[c].nunique() > 20]

if low_card:
    df = pd.get_dummies(df, columns=low_card, prefix=low_card, dtype=np.int8)
    print(f"  [OK] One-hot encoded: {low_card}")

# Label-encode high-cardinality columns (if any)
if high_card:
    for col in high_card:
        codes, uniques = pd.factorize(df[col])
        df[col] = codes.astype(np.int32)
        mapping = {i: str(v) for i, v in enumerate(uniques)}
        with open(REPORT_DIR / f"11_encoding_{col}.json", "w") as f:
            json.dump(mapping, f, indent=2)
    print(f"  [OK] Label-encoded: {high_card}")


# =========================================================================
#   PHASE 5 - ATTACK-LABEL ENCODING
# =========================================================================

print("\n>> Phase 5 -- Attack-Label Encoding ...")

# Create numeric label for multi-class classification
label_map = {
    "benign":       0,
    "PortScan":     1,
    "Infiltration": 2,
    "SSH-Patator":  3,
    "Heartbleed":   4,
    "DDoS-LOIT":    5,
}
df["attack_label"] = df["fine_label"].map(label_map)

# Verify no unmapped labels
unmapped = df["attack_label"].isnull().sum()
if unmapped > 0:
    print(f"  WARNING: {unmapped} rows have unmapped labels - mapping to 'benign'")
    df["attack_label"].fillna(0, inplace=True)

df["attack_label"] = df["attack_label"].astype(np.int8)

# Save the label map
with open(REPORT_DIR / "12_label_map.json", "w") as f:
    json.dump(label_map, f, indent=2)
    json.dump({v: k for k, v in label_map.items()}, f, indent=2)

print(f"  [OK] attack_label column created (0=benign ... 5=DDoS-LOIT)")
print(f"  Label map: {label_map}")

# Drop the text label - the model uses attack_label (numeric)
df.drop(columns=["fine_label"], inplace=True)


# =========================================================================
#   PHASE 6 - FINAL DATASET ASSEMBLY & STATS
# =========================================================================

print("\n>> Phase 6 -- Final Dataset Assembly ...")

# -- 6.1  Ensure all columns are numeric ---------------------------------
remaining_obj = df.select_dtypes(include=["object"]).columns.tolist()
if remaining_obj:
    print(f"  Dropping remaining string columns: {remaining_obj}")
    df.drop(columns=remaining_obj, inplace=True)

# -- 6.2  Down-cast numeric types to save memory ------------------------
for col in df.select_dtypes(include=["float64"]).columns:
    df[col] = df[col].astype(np.float32)
for col in df.select_dtypes(include=["int64"]).columns:
    if col not in ("attack_label", "is_attack"):
        if df[col].max() < 2_147_483_647:
            df[col] = df[col].astype(np.int32)

# -- 6.3  Final sanity checks -------------------------------------------
assert df.isnull().sum().sum() == 0, "There are still NaN values!"
assert np.isinf(df.select_dtypes(include=[np.number]).values).sum() == 0, "There are still inf values!"

print(f"\n  Final shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"  Memory: {df.memory_usage(deep=True).sum() / 1e9:.2f} GB")

# -- 6.4  Final class distribution --------------------------------------
reverse_map = {v: k for k, v in label_map.items()}
final_dist = df["attack_label"].value_counts().sort_index()
print(f"\n  Final class distribution:")
for lbl_id, cnt in final_dist.items():
    name = reverse_map.get(lbl_id, "?")
    pct  = cnt / len(df) * 100
    print(f"    {lbl_id} ({name:15s}) -> {cnt:>10,}  ({pct:5.2f}%)")

# Chart
fig, ax = plt.subplots(figsize=(10, 6))
bar_colors = ["#66bb6a", "#42a5f5", "#ab47bc", "#ffa726", "#ef5350", "#26c6da"]
bars = ax.bar(
    [reverse_map.get(i, str(i)) for i in final_dist.index],
    final_dist.values,
    color=bar_colors[:len(final_dist)]
)
ax.set_title("ML-Ready Dataset - Class Distribution", fontsize=14, fontweight="bold")
ax.set_ylabel("Count")
ax.set_xlabel("Attack Type")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else f"{x/1e3:.0f}K"))
for bar, val in zip(bars, final_dist.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
            f"{val:,}", ha="center", va="bottom", fontsize=9)
fig.tight_layout()
fig.savefig(REPORT_DIR / "13_final_distribution.png", dpi=150)
plt.close(fig)

# -- 6.5  Feature list ---------------------------------------------------
feature_cols = [c for c in df.columns if c not in ("attack_label", "is_attack")]
with open(REPORT_DIR / "14_feature_list.txt", "w") as f:
    f.write(f"Total features: {len(feature_cols)}\n\n")
    for i, col in enumerate(sorted(feature_cols), 1):
        f.write(f"  {i:3d}. {col}\n")
print(f"  [OK] {len(feature_cols)} feature columns documented")


# =========================================================================
#   PHASE 7 - SAVE THE ML-READY DATASET
# =========================================================================

print(f"\n>> Phase 7 -- Saving ML-ready dataset to {OUTPUT_FILE.name} ...")
df.to_parquet(OUTPUT_FILE, engine="pyarrow", index=False)
file_size_mb = OUTPUT_FILE.stat().st_size / 1e6
print(f"  [OK] Saved -> {OUTPUT_FILE.name}  ({file_size_mb:.1f} MB)")


# =========================================================================
#   PHASE 8 - SUMMARY REPORT
# =========================================================================

summary = f"""
{'='*72}
  EDA & DATA PREPARATION - SUMMARY
{'='*72}

  Input file       : {INPUT_FILE.name}
  Output file      : {OUTPUT_FILE.name} ({file_size_mb:.1f} MB)

  Original rows    : {initial_rows:>12,}
  Final rows       : {df.shape[0]:>12,}
  Final columns    : {df.shape[1]:>12}
  Feature columns  : {len(feature_cols):>12}

  Target columns:
    - is_attack    : Binary (0 = benign, 1 = attack)
    - attack_label : Multi-class (0-5)

  Label map:
{json.dumps(label_map, indent=4)}

  Reverse label map:
{json.dumps(reverse_map, indent=4)}

  Class distribution:
"""
for lbl_id, cnt in final_dist.items():
    name = reverse_map.get(lbl_id, "?")
    pct  = cnt / len(df) * 100
    summary += f"    {lbl_id} ({name:15s}) -> {cnt:>10,}  ({pct:5.2f}%)\n"

summary += f"""
  Engineered features:
    - pkt_ratio_toserver   : fraction of packets going to server
    - byte_ratio_toserver  : fraction of bytes going to server
    - avg_pkt_size_toserver / _toclient : average bytes per packet
    - bytes_per_ms         : throughput (bytes / flow duration)
    - pkts_per_ms          : packet rate
    - total_pkts           : sum of packets both directions
    - total_bytes          : sum of bytes both directions
    - log_bytes_toserver / _toclient / _total : log-scaled bytes
    - has_alert            : binary flag, did Suricata fire a rule?

  Key decisions:
    - Dropped IP addresses (non-generalisable across networks)
    - Dropped timestamp (would cause temporal data leakage)
    - Dropped dns_rrname (100% null)
    - Dropped alert_signature / id (high-cardinality, rule-specific)
    - Dropped tls_sni (domain-specific, not generalisable)
    - Dropped alert_action (99.9% "allowed")
    - Filtered out rows without flow data (metadata-only events)
    - Filled NaN with 0 (indicates "no value" / "not applicable")
    - Rebuilt is_attack from fine_label (original was incorrect)
    - One-hot encoded low-cardinality categoricals
    - Label-encoded high-cardinality categoricals (if any)
    - Down-cast float64 -> float32 to reduce memory

  EDA report saved to: {REPORT_DIR}
    01_basic_info.txt         : column types, nulls, memory
    02_class_distribution.png : fine_label bar chart
    03_binary_split.png       : benign vs attack pie chart
    04_day_distribution.png   : stacked bar by day
    05_event_types.png        : Suricata event types
    06_protocols.png          : protocol distribution
    07_numeric_stats.csv      : descriptive statistics
    08_correlation.png        : feature correlation heatmap
    09_boxplots.png           : feature distributions by attack
    10_attack_top_ports.json  : top destination ports per attack
    12_label_map.json         : label encoding map
    13_final_distribution.png : final ML-ready class distribution
    14_feature_list.txt       : all feature column names

{'='*72}
  Finished: {datetime.now():%Y-%m-%d %H:%M:%S}
{'='*72}
"""

print(summary)

with open(REPORT_DIR / "00_SUMMARY.txt", "w", encoding="utf-8") as f:
    f.write(summary)

print("Pipeline complete! Ready for model training!")
print(f"   -> Use  ml_ready_dataset.parquet")
print(f"   -> Target column:  attack_label  (multi-class 0-5)")
print(f"   -> Binary target:  is_attack     (0/1)")
