
#!/usr/bin/env python3

"""
SHAP Analysis for a Single Saved Maternal Health LightGBM Model

Dataset:
    Dataset 1 internal holdout test set (107 observations)

Outputs:
    1. SHAP Summary Beeswarm Plot
    2. SHAP Feature Importance Bar Plot
    3. Combined Side-by-Side SHAP Figure
    4. SHAP Values CSV
    5. SHAP Feature Ranking CSV

No model retraining is performed.
"""

from pathlib import Path

import joblib
import lightgbm as lgb
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PATH = Path(
    "lightgbm_loss_ablation_models/"
    "LightGBM_weighted_logloss_alpha3_beta2_50pct.txt"
)

DATASET_PATH = "Dataset_1_processed.csv"

TARGET_COLUMN = "RiskLevel"

OUTPUT_DIR = Path("SHAP_Analysis_Dataset1")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_HOLDOUT_SAMPLES = 107

MAX_FEATURES = 15

RANDOM_STATE = 42

TEST_SIZE = 0.10


# ============================================================
# 2. LOAD SAVED LIGHTGBM MODEL
# ============================================================

print("=" * 70)
print("LOADING SAVED LIGHTGBM MODEL")
print("=" * 70)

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
# 3. LOAD DATASET 1
# ============================================================

print("\n" + "=" * 70)
print("LOADING DATASET 1")
print("=" * 70)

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

print("Total Dataset 1 records:", len(df))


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

y = df[TARGET_COLUMN].astype(int)


# ============================================================
# 5. PREPARE FEATURES
# ============================================================

X = df.drop(
    columns=[TARGET_COLUMN]
).copy()

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

missing_features = [
    feature
    for feature in expected_features
    if feature not in X.columns
]

if missing_features:

    raise ValueError(
        f"Missing model features: {missing_features}"
    )

# Exact feature names and order used during model training
X = X[expected_features]


# ============================================================
# 6. RECONSTRUCT DATASET 1 HOLDOUT TEST SET
# ============================================================

print("\n" + "=" * 70)
print("RECONSTRUCTING DATASET 1 HOLDOUT TEST SET")
print("=" * 70)

# Stratified 90:10 split.
# This should match the original manuscript test split.

X_train, X_holdout, y_train, y_holdout = train_test_split(

    X,

    y,

    test_size=TEST_SIZE,

    stratify=y,

    random_state=RANDOM_STATE

)

print("Dataset 1 training samples:", len(X_train))

print("Dataset 1 holdout samples:", len(X_holdout))

print("\nHoldout class distribution:")

print(
    y_holdout.value_counts().sort_index()
)

if len(X_holdout) != EXPECTED_HOLDOUT_SAMPLES:

    raise ValueError(

        f"Expected {EXPECTED_HOLDOUT_SAMPLES} holdout samples, "
        f"but obtained {len(X_holdout)}.\n"
        "Check the original dataset split and random seed."

    )

print(
    "\nVERIFIED: SHAP will use exactly 107 Dataset 1 "
    "holdout samples."
)


# ============================================================
# 7. COMPUTE SHAP VALUES
# ============================================================

print("\n" + "=" * 70)
print("COMPUTING SHAP VALUES")
print("=" * 70)

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(
    X_holdout
)

# Binary classification:
# Select SHAP values corresponding to High-risk class (1)

if isinstance(shap_values, list):

    shap_values_high = shap_values[1]

elif (
    isinstance(shap_values, np.ndarray)
    and shap_values.ndim == 3
):

    shap_values_high = shap_values[:, :, 1]

else:

    shap_values_high = shap_values

shap_values_high = np.asarray(
    shap_values_high
)

print("SHAP computation completed.")

print("SHAP array shape:", shap_values_high.shape)

if shap_values_high.shape != (
    len(X_holdout),
    len(expected_features)
):

    raise ValueError(
        "Unexpected SHAP array dimensions."
    )


# ============================================================
# 8. GENERATE SHAP BEESWARM PLOT
# ============================================================

print("\nGenerating SHAP beeswarm plot...")

plt.figure(figsize=(10, 7))

shap.summary_plot(

    shap_values_high,

    X_holdout,

    feature_names=expected_features,

    max_display=MAX_FEATURES,

    plot_type="dot",

    show=False

)

plt.title(

    "SHAP Summary for High-Risk Maternal Health Prediction",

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

plt.close()


# ============================================================
# 9. GENERATE SHAP FEATURE IMPORTANCE BAR PLOT
# ============================================================

print("\nGenerating SHAP feature importance plot...")

plt.figure(figsize=(10, 7))

shap.summary_plot(

    shap_values_high,

    X_holdout,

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

plt.close()


# ============================================================
# 10. CREATE SIDE-BY-SIDE SHAP FIGURE
# ============================================================

print("\nCreating side-by-side SHAP figure...")

# Create combined figure using the two SHAP plots
fig, axes = plt.subplots(
    1,
    2,
    figsize=(20, 8)
)

# Beeswarm plot
plt.sca(axes[0])

shap.summary_plot(

    shap_values_high,

    X_holdout,

    feature_names=expected_features,

    max_display=MAX_FEATURES,

    plot_type="dot",

    show=False

)

axes[0].set_title(
    "(a) SHAP Summary Beeswarm",
    fontsize=14
)


# Feature importance plot
plt.sca(axes[1])

shap.summary_plot(

    shap_values_high,

    X_holdout,

    feature_names=expected_features,

    max_display=MAX_FEATURES,

    plot_type="bar",

    show=False

)

axes[1].set_title(
    "(b) SHAP Feature Importance",
    fontsize=14
)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "SHAP_Combined_SideBySide.png",

    dpi=600,

    bbox_inches="tight"

)

plt.savefig(

    OUTPUT_DIR / "SHAP_Combined_SideBySide.pdf",

    bbox_inches="tight"

)

plt.close()


# ============================================================
# 11. SAVE SHAP VALUES CSV
# ============================================================

print("\nSaving SHAP values CSV...")

shap_df = pd.DataFrame(

    shap_values_high,

    columns=expected_features,

    index=X_holdout.index

)

shap_df.to_csv(

    OUTPUT_DIR / "SHAP_Values.csv",

    index=False

)


# ============================================================
# 12. SAVE SHAP FEATURE RANKING
# ============================================================

print("\nCalculating SHAP feature ranking...")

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

    feature_importance.to_string(
        index=False
    )

)


# ============================================================
# 13. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)

print("SHAP ANALYSIS COMPLETED")

print("=" * 70)

print("\nDataset used: Dataset 1 internal holdout")

print("Number of SHAP samples:", len(X_holdout))

print("Expected samples:", EXPECTED_HOLDOUT_SAMPLES)

print("\nOutput directory:")

print(
    OUTPUT_DIR.resolve()
)

print("\nGenerated files:")

print("1. SHAP_Summary_Beeswarm.png")

print("2. SHAP_Summary_Beeswarm.pdf")

print("3. SHAP_Feature_Importance.png")

print("4. SHAP_Feature_Importance.pdf")

print("5. SHAP_Combined_SideBySide.png")

print("6. SHAP_Combined_SideBySide.pdf")

print("7. SHAP_Values.csv")

print("8. SHAP_Feature_Ranking.csv")

print("\nAll results saved in SHAP_Analysis_Dataset1.")