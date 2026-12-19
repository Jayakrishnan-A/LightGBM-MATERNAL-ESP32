#!/usr/bin/env python3

"""
SHAP Analysis for a Single Saved Maternal Health LightGBM Model

Output:
    1. SHAP Summary Beeswarm Plot
    2. SHAP Feature Importance Bar Plot
    3. SHAP Values CSV

No model retraining is performed.
"""

from pathlib import Path

import joblib
import lightgbm as lgb
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Select ONE saved model
MODEL_PATH = Path(
    "lightgbm_loss_ablation_models/LightGBM_weighted_logloss_alpha3_beta2_50pct.txt"
)

# External Dataset 2
DATASET_PATH = "Dataset_2_processed.csv"

TARGET_COLUMN = "RiskLevel"

# Output directory
OUTPUT_DIR = Path("SHAP_Analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Maximum number of samples to display in the SHAP plot
MAX_SAMPLES = 230

# Number of features displayed in the plot
MAX_FEATURES = 15

# Random seed
RANDOM_STATE = 42


# ============================================================
# 2. LOAD THE SINGLE SAVED MODEL
# ============================================================

print("=" * 60)
print("Loading Saved LightGBM Model")
print("=" * 60)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Saved model not found: {MODEL_PATH}"
    )

if MODEL_PATH.suffix.lower() == ".pkl":

    model = joblib.load(MODEL_PATH)

    expected_features = list(model.feature_name_)

    print("Model type: Pickle / sklearn LightGBM")

elif MODEL_PATH.suffix.lower() == ".txt":

    model = lgb.Booster(
        model_file=str(MODEL_PATH)
    )

    expected_features = list(model.feature_name())

    print("Model type: Native LightGBM Booster")

else:

    raise ValueError(
        "Model must be a .pkl or .txt file."
    )

print("Selected model:", MODEL_PATH.name)
print("Number of model features:", len(expected_features))


# ============================================================
# 3. LOAD EXTERNAL DATASET
# ============================================================

print("\nLoading external Dataset 2...")

df = pd.read_csv(DATASET_PATH)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        f"Target column '{TARGET_COLUMN}' not found."
    )

df = df.dropna(
    subset=[TARGET_COLUMN]
).copy()


# ============================================================
# 4. ENCODE TARGET LABELS
# ============================================================

labels = (
    df[TARGET_COLUMN]
    .astype(str)
    .str.strip()
    .str.lower()
)

label_map = {
    "low": 0,
    "high": 1,
    "0": 0,
    "1": 1,
}

df[TARGET_COLUMN] = labels.map(label_map)

if df[TARGET_COLUMN].isna().any():

    raise ValueError(
        "Unknown target labels detected."
    )

y_test = df[TARGET_COLUMN].astype(int)


# ============================================================
# 5. PREPARE FEATURES IN THE MODEL'S EXACT ORDER
# ============================================================

X_test = df.drop(
    columns=[TARGET_COLUMN]
).copy()

X_test = X_test.apply(
    pd.to_numeric,
    errors="coerce"
)

missing_features = [
    feature
    for feature in expected_features
    if feature not in X_test.columns
]

if missing_features:

    raise ValueError(
        f"Missing model features: {missing_features}"
    )

# Exact feature names and order used during model training
X_test = X_test[expected_features]


# ============================================================
# 6. REMOVE DATASET 2 ROWS OVERLAPPING WITH DATASET 1
# ============================================================

DATASET1_PATH = "Dataset_1_processed.csv"

df1 = pd.read_csv(DATASET1_PATH)

df1 = df1.replace(
    [np.inf, -np.inf],
    np.nan
)

X1 = df1.drop(
    columns=[TARGET_COLUMN]
).copy()

X1 = X1.apply(
    pd.to_numeric,
    errors="coerce"
)

# Use common features to identify overlapping rows
common_features = [
    feature
    for feature in expected_features
    if feature in X1.columns
]

if len(common_features) != len(expected_features):

    raise ValueError(
        "Dataset 1 does not contain all model features."
    )


def create_row_keys(X):

    X_key = X.copy()

    for column in X_key.columns:

        X_key[column] = X_key[column].map(
            lambda value:
            "<MISSING>" if pd.isna(value) else value
        )

    return pd.Series(
        list(map(tuple, X_key.to_numpy())),
        index=X_key.index
    )


dataset1_keys = set(
    create_row_keys(X1[common_features])
)

dataset2_keys = create_row_keys(
    X_test[common_features]
)

duplicate_mask = dataset2_keys.isin(
    dataset1_keys
)

# Retain external Dataset 2 records not overlapping Dataset 1
X_test = X_test.loc[
    ~duplicate_mask
].copy()

y_test = y_test.loc[
    ~duplicate_mask
].copy()

print("\nDataset 2 SHAP samples after duplicate removal:", len(X_test))


# ============================================================
# 7. SELECT SAMPLES FOR SHAP ANALYSIS
# ============================================================

if len(X_test) > MAX_SAMPLES:

    X_shap = X_test.sample(
        n=MAX_SAMPLES,
        random_state=RANDOM_STATE
    )

else:

    X_shap = X_test.copy()

print("Samples used for SHAP:", len(X_shap))


# ============================================================
# 8. COMPUTE SHAP VALUES
# ============================================================

print("\nComputing SHAP values...")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(
    X_shap
)

# Binary classification:
# Select SHAP values corresponding to High-risk class (1)
if isinstance(shap_values, list):

    shap_values_high = shap_values[1]

elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:

    shap_values_high = shap_values[:, :, 1]

else:

    shap_values_high = shap_values

print("SHAP computation completed.")


# ============================================================
# 9. SHAP SUMMARY BEESWARM PLOT
# ============================================================

print("\nGenerating SHAP summary beeswarm plot...")

plt.figure(figsize=(10, 6))

shap.summary_plot(
    shap_values_high,
    X_shap,
    feature_names=expected_features,
    max_display=MAX_FEATURES,
    plot_type="dot",
    show=False
)

plt.title(
    "SHAP Summary Plot for High-Risk Maternal Health Prediction",
    fontsize=13
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "SHAP_Summary_Beeswarm.png",
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    OUTPUT_DIR / "SHAP_Summary_Beeswarm.pdf",
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 10. SHAP FEATURE IMPORTANCE BAR PLOT
# ============================================================

print("\nGenerating SHAP feature importance bar plot...")

plt.figure(figsize=(10, 6))

shap.summary_plot(
    shap_values_high,
    X_shap,
    feature_names=expected_features,
    max_display=MAX_FEATURES,
    plot_type="bar",
    show=False
)

plt.title(
    "SHAP Feature Importance",
    fontsize=13
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "SHAP_Feature_Importance.png",
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    OUTPUT_DIR / "SHAP_Feature_Importance.pdf",
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 11. SAVE SHAP VALUES TO CSV
# ============================================================

shap_df = pd.DataFrame(
    shap_values_high,
    columns=expected_features,
    index=X_shap.index
)

shap_df.to_csv(
    OUTPUT_DIR / "SHAP_Values.csv",
    index=False
)


# ============================================================
# 12. SAVE SHAP FEATURE RANKING
# ============================================================

feature_importance = pd.DataFrame({

    "Feature": expected_features,

    "Mean_Absolute_SHAP": np.abs(
        shap_values_high
    ).mean(axis=0)

})

feature_importance = feature_importance.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

feature_importance.to_csv(
    OUTPUT_DIR / "SHAP_Feature_Ranking.csv",
    index=False
)

print("\nSHAP Feature Ranking:")
print(
    feature_importance.to_string(index=False)
)


# ============================================================
# 13. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 60)
print("SHAP ANALYSIS COMPLETED")
print("=" * 60)

print("Output directory:", OUTPUT_DIR.resolve())

print("\nGenerated files:")
print("1. SHAP_Summary_Beeswarm.png")
print("2. SHAP_Summary_Beeswarm.pdf")
print("3. SHAP_Feature_Importance.png")
print("4. SHAP_Feature_Importance.pdf")
print("5. SHAP_Values.csv")
print("6. SHAP_Feature_Ranking.csv")