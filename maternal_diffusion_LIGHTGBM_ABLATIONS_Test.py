
# ============================================================
# Evaluate ALL saved LightGBM models on:
# 1. Original external Dataset 2
# 2. Dataset 2 after removing rows also present in Dataset 1
#
# Additional output:
# Dataset2_Duplicates_Removed_LightGBM_Test_Results.csv
# ============================================================

from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import time

from scipy.special import expit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

DATASET1_PATH = "Dataset_1_processed.csv"  # Change to your Dataset 1 filename
DATASET2_PATH = "Dataset_2_processed.csv"

TARGET_COLUMN = "RiskLevel"

MODEL_DIR = Path("lightgbm_loss_ablation_models")
THRESHOLD = 0.50

RESULTS_PATH = "Dataset2_LightGBM_Model_Test_Results.csv"
PREDICTIONS_PATH = "Dataset2_LightGBM_Model_Predictions.csv"

DUPLICATES_REMOVED_RESULTS_PATH = (
    "Dataset2_No_Duplicates_LightGBM_Test_Results.csv"
)

LABEL_MAP = {
    "Low": 0,
    "High": 1,
}

# ------------------------------------------------------------
# 2. Load and prepare Dataset 2
# ------------------------------------------------------------

# ------------------------------------------------------------
# 2. Load and prepare Dataset 2
# ------------------------------------------------------------

df2 = pd.read_csv(DATASET2_PATH)
df2 = df2.replace([np.inf, -np.inf], np.nan)

if TARGET_COLUMN not in df2.columns:
    raise ValueError(
        f"Target column '{TARGET_COLUMN}' not found in Dataset 2."
    )

df2 = df2.dropna(subset=[TARGET_COLUMN]).copy()

# Map text labels to binary values: Low = 0, High = 1
labels = df2[TARGET_COLUMN].astype(str).str.strip().str.lower()

label_map = {
    "low": 0,
    "high": 1,
    "0": 0,
    "1": 1,
}

df2[TARGET_COLUMN] = labels.map(label_map)

if df2[TARGET_COLUMN].isna().any():
    unknown_labels = labels[df2[TARGET_COLUMN].isna()].unique()
    raise ValueError(
        f"Unrecognized RiskLevel labels: {unknown_labels}. "
        "Please update label_map."
    )

y_test = df2[TARGET_COLUMN].astype(int)

X_test = df2.drop(columns=[TARGET_COLUMN]).copy()
X_test = X_test.apply(pd.to_numeric, errors="coerce")

print("Dataset 2 samples:", len(df2))
print("Dataset 2 class counts:")
print(y_test.value_counts().sort_index())

print("Dataset 2 original samples:", len(df2))
print("Dataset 2 class counts:")
print(y_test.value_counts().sort_index())

# ------------------------------------------------------------
# 3. Load Dataset 1 and identify overlapping feature rows
# ------------------------------------------------------------

# ------------------------------------------------------------
# 3. Load Dataset 1 and identify overlapping feature rows
# ------------------------------------------------------------

df1 = pd.read_csv(DATASET1_PATH)
df1 = df1.replace([np.inf, -np.inf], np.nan)

if TARGET_COLUMN not in df1.columns:
    raise ValueError(
        f"Target column '{TARGET_COLUMN}' not found in Dataset 1."
    )

df1 = df1.dropna(subset=[TARGET_COLUMN]).copy()

X1 = df1.drop(columns=[TARGET_COLUMN]).copy()
X1 = X1.apply(pd.to_numeric, errors="coerce")

# Find feature columns common to both datasets
common_features = [
    feature for feature in X1.columns
    if feature in X_test.columns
]

if not common_features:
    raise ValueError(
        "No common feature columns found between Dataset 1 and Dataset 2."
    )

# Use the same feature columns and order in both datasets
X1_common = X1[common_features].copy()
X2_common = X_test[common_features].copy()

# Create row keys, treating missing values consistently
def create_row_keys(X):
    X_key = X.copy()

    for column in X_key.columns:
        X_key[column] = X_key[column].map(
            lambda value: "<MISSING>" if pd.isna(value) else value
        )

    return pd.Series(
        list(map(tuple, X_key.to_numpy())),
        index=X_key.index
    )

dataset1_keys = set(create_row_keys(X1_common))
dataset2_keys = create_row_keys(X2_common)

# Identify Dataset 2 rows that also occur in Dataset 1
duplicate_mask = dataset2_keys.isin(dataset1_keys)

# Remove those rows from Dataset 2
X_test_deduplicated = X_test.loc[~duplicate_mask].copy()
y_test_deduplicated = y_test.loc[~duplicate_mask].copy()

print("\n========== Duplicate Removal ==========")
print("Dataset 1 feature rows:", len(X1_common))
print("Dataset 2 original rows:", len(X_test))
print(
    "Dataset 2 rows also found in Dataset 1:",
    int(duplicate_mask.sum())
)
print(
    "Dataset 2 rows after duplicate removal:",
    len(X_test_deduplicated)
)
print("Remaining Dataset 2 class counts:")
print(y_test_deduplicated.value_counts().sort_index())

if len(X_test_deduplicated) == 0:
    raise ValueError(
        "No Dataset 2 rows remain after removing rows also found in Dataset 1."
    )
    
# ------------------------------------------------------------
# 4. Find all saved models
# ------------------------------------------------------------

if not MODEL_DIR.exists():
    raise FileNotFoundError(f"Model folder not found: {MODEL_DIR}")

model_files = sorted(
    list(MODEL_DIR.glob("*.pkl")) +
    list(MODEL_DIR.glob("*.txt"))
)

if not model_files:
    raise FileNotFoundError(
        f"No .pkl or .txt models found in {MODEL_DIR}"
    )

print(f"\nFound {len(model_files)} saved model files.")

# ------------------------------------------------------------
# 5. Helper function for predictions
# ------------------------------------------------------------

def predict_probabilities(model, model_type, X):
    """
    Return positive-class probabilities for a saved LightGBM model.
    """

    if model_type == "pkl":
        objective = model.get_params().get("objective", "binary")

        # Custom objective models may return raw scores
        if callable(objective):
            raw_scores = model.predict(X, raw_score=True)
            probabilities = expit(
                np.asarray(raw_scores, dtype=np.float64)
            )
        else:
            probabilities = model.predict_proba(X)[:, 1]

    else:
        # Native .txt files are treated as custom weighted-loss models
        raw_scores = model.predict(X, raw_score=True)
        probabilities = expit(
            np.asarray(raw_scores, dtype=np.float64)
        )

    return np.asarray(probabilities, dtype=np.float64)


# ------------------------------------------------------------
# 6. Helper function to calculate metrics
# ------------------------------------------------------------

def calculate_metrics(y_true, probabilities):
    """
    Calculate binary classification metrics using the fixed threshold.
    """

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=np.float64)

    y_pred = (probabilities >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # ROC-AUC requires both classes to be present
    if len(np.unique(y_true)) == 2:
        auc = roc_auc_score(y_true, probabilities)
    else:
        auc = np.nan

    metrics = {
        "Threshold": THRESHOLD,
        "Test Samples": len(y_true),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1-score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC-AUC": auc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }

    return metrics, y_pred


# ------------------------------------------------------------
# 7. Evaluate each model
# ------------------------------------------------------------

all_results = []
all_predictions = []
duplicates_removed_results = []

for model_path in model_files:

    print(f"\nEvaluating: {model_path.name}")

    try:
        # Load model
        if model_path.suffix.lower() == ".pkl":
            model = joblib.load(model_path)
            model_type = "pkl"

        elif model_path.suffix.lower() == ".txt":
            model = lgb.Booster(model_file=str(model_path))
            model_type = "txt"

        else:
            continue

        # Determine expected feature names
        if model_type == "pkl":
            expected_features = list(model.feature_name_)
        else:
            expected_features = list(model.feature_name())

        missing_features = [
            col for col in expected_features
            if col not in X_test.columns
        ]

        if missing_features:
            raise ValueError(
                f"Dataset 2 is missing model features: {missing_features}"
            )

        # Match the model's expected feature order
        X_model = X_test[expected_features]
        X_deduplicated_model = X_test_deduplicated[expected_features]

        # ----------------------------------------------------
        # Evaluate on original Dataset 2
        # ----------------------------------------------------

        inference_start = time.perf_counter()
        probabilities = predict_probabilities(
            model, model_type, X_model
        )
        inference_time = time.perf_counter() - inference_start
        inference_time_ms_per_sample = (
            inference_time * 1000 / len(X_model)
        )

        result_metrics, y_pred = calculate_metrics(
            y_test, probabilities
        )

        result = {
            "Model": model_path.name,
            **result_metrics,
            "Inference Time (ms/sample)": inference_time_ms_per_sample,
        }

        all_results.append(result)

        # Store original Dataset 2 predictions
        prediction_df = pd.DataFrame({
            "Model": model_path.name,
            "Actual_Label": y_test.to_numpy(),
            "Predicted_Label": y_pred,
            "High_Risk_Probability": probabilities,
        })

        all_predictions.append(prediction_df)

        print(
            "Original Dataset 2: "
            f"Accuracy={result_metrics['Accuracy']:.4f}, "
            f"Precision={result_metrics['Precision']:.4f}, "
            f"Recall={result_metrics['Recall']:.4f}, "
            f"F1={result_metrics['F1-score']:.4f}, "
            f"AUC={result_metrics['ROC-AUC']:.4f}, "
            f"FN={result_metrics['FN']}, "
            f"Inference Time={inference_time_ms_per_sample:.6f} ms/sample"
        )

        # ----------------------------------------------------
        # Evaluate on duplicate-removed Dataset 2
        # ----------------------------------------------------

        probabilities_deduplicated = predict_probabilities(
            model,
            model_type,
            X_deduplicated_model
        )

        deduplicated_metrics, _ = calculate_metrics(
            y_test_deduplicated,
            probabilities_deduplicated
        )

        duplicates_removed_results.append({
            "Model": model_path.name,
            **deduplicated_metrics,
        })

        print(
            "Duplicate-removed Dataset 2: "
            f"Accuracy={deduplicated_metrics['Accuracy']:.4f}, "
            f"Precision={deduplicated_metrics['Precision']:.4f}, "
            f"Recall={deduplicated_metrics['Recall']:.4f}, "
            f"F1={deduplicated_metrics['F1-score']:.4f}, "
            f"AUC={deduplicated_metrics['ROC-AUC']:.4f}, "
            f"FN={deduplicated_metrics['FN']}"
        )

    except Exception as e:
        print(f"Could not evaluate {model_path.name}: {e}")

# ------------------------------------------------------------
# 8. Save original Dataset 2 results and predictions
# ------------------------------------------------------------

if not all_results:
    raise RuntimeError(
        "No models were successfully evaluated. Check model files, "
        "feature names, and Dataset 2 label encoding."
    )

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by="F1-score",
    ascending=False
).reset_index(drop=True)

print("\n========== Dataset 2: All LightGBM Models ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    RESULTS_PATH,
    index=False
)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)

# ------------------------------------------------------------
# 9. Save duplicate-removed Dataset 2 test results
# ------------------------------------------------------------

if not duplicates_removed_results:
    raise RuntimeError(
        "No duplicate-removed results were generated."
    )

duplicates_removed_df = pd.DataFrame(
    duplicates_removed_results
)

duplicates_removed_df = duplicates_removed_df.sort_values(
    by="F1-score",
    ascending=False
).reset_index(drop=True)

print(
    "\n========== Dataset 2: Duplicate-Removed Test Results =========="
)
print(duplicates_removed_df.to_string(index=False))

duplicates_removed_df.to_csv(
    DUPLICATES_REMOVED_RESULTS_PATH,
    index=False
)

# ------------------------------------------------------------
# 10. Report saved files
# ------------------------------------------------------------

print("\nSaved files:")
print(f"- {RESULTS_PATH}")
print(f"- {PREDICTIONS_PATH}")
print(f"- {DUPLICATES_REMOVED_RESULTS_PATH}")

# # ============================================================
# # Evaluate ALL saved LightGBM models on external Dataset 2
# # ============================================================

# from pathlib import Path

# import joblib
# import lightgbm as lgb
# import numpy as np
# import pandas as pd

# from scipy.special import expit
# from sklearn.metrics import (
#     accuracy_score,
#     precision_score,
#     recall_score,
#     f1_score,
#     roc_auc_score,
#     confusion_matrix,
# )

# # ------------------------------------------------------------
# # 1. Configuration
# # ------------------------------------------------------------

# DATASET2_PATH = "Dataset_2_processed.csv"
# TARGET_COLUMN = "RiskLevel"

# MODEL_DIR = Path("lightgbm_loss_ablation_models")
# THRESHOLD = 0.50

# # Adjust if Dataset 2 uses different text labels
# LABEL_MAP = {
#     "Low": 0,
#     "High": 1,
# }

# # ------------------------------------------------------------
# # 2. Load and prepare Dataset 2
# # ------------------------------------------------------------

# df = pd.read_csv(DATASET2_PATH)
# df = df.replace([np.inf, -np.inf], np.nan)

# if TARGET_COLUMN not in df.columns:
#     raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

# df = df.dropna(subset=[TARGET_COLUMN]).copy()

# # Map text labels to binary values, if necessary
# if df[TARGET_COLUMN].dtype == object:
#     original_labels = df[TARGET_COLUMN].astype(str).str.strip()
#     df[TARGET_COLUMN] = original_labels.map(LABEL_MAP)

# if df[TARGET_COLUMN].isna().any():
#     raise ValueError(
#         "Some labels could not be mapped. Check LABEL_MAP and "
#         "the labels in Dataset 2."
#     )

# LABEL_MAP = {
#     "Low": 0,
#     "High": 1,
# }

# df[TARGET_COLUMN] = (
#     df[TARGET_COLUMN].astype(str).str.strip().map(LABEL_MAP)
# )

# if df[TARGET_COLUMN].isna().any():
#     raise ValueError("Unrecognized target labels. Check the labels in Dataset 2.")

# y_test = df[TARGET_COLUMN].astype(int)
# X_test = df.drop(columns=[TARGET_COLUMN]).copy()
# X_test = X_test.apply(pd.to_numeric, errors="coerce")

# print("Dataset 2 samples:", len(df))
# print("Dataset 2 class counts:")
# print(y_test.value_counts().sort_index())

# # ------------------------------------------------------------
# # 3. Find all saved models
# # ------------------------------------------------------------

# if not MODEL_DIR.exists():
#     raise FileNotFoundError(f"Model folder not found: {MODEL_DIR}")

# model_files = sorted(
#     list(MODEL_DIR.glob("*.pkl")) +
#     list(MODEL_DIR.glob("*.txt"))
# )

# if not model_files:
#     raise FileNotFoundError(f"No .pkl or .txt models found in {MODEL_DIR}")

# print(f"\nFound {len(model_files)} saved model files.")

# # ------------------------------------------------------------
# # 4. Evaluate each model
# # ------------------------------------------------------------

# all_results = []
# all_predictions = []

# for model_path in model_files:

#     print(f"\nEvaluating: {model_path.name}")

#     try:
#         # Load model
#         if model_path.suffix.lower() == ".pkl":
#             model = joblib.load(model_path)
#             model_type = "pkl"
#         elif model_path.suffix.lower() == ".txt":
#             model = lgb.Booster(model_file=str(model_path))
#             model_type = "txt"
#         else:
#             continue

#         # Determine expected feature names
#         if model_type == "pkl":
#             expected_features = list(model.feature_name_)
#         else:
#             expected_features = list(model.feature_name())

#         missing_features = [
#             col for col in expected_features if col not in X_test.columns
#         ]

#         if missing_features:
#             raise ValueError(
#                 f"Dataset 2 is missing features: {missing_features}"
#             )

#         # Match the training feature order
#         X_model = X_test[expected_features]

#         # Predict positive-class probabilities
#         if model_type == "pkl":
#             objective = model.get_params().get("objective", "binary")

#             # Custom objective models may return raw scores
#             if callable(objective):
#                 raw_scores = model.predict(X_model, raw_score=True)
#                 probabilities = expit(
#                     np.asarray(raw_scores, dtype=np.float64)
#                 )
#             else:
#                 probabilities = model.predict_proba(X_model)[:, 1]

#         else:
#             # Native .txt files are the custom weighted-loss models
#             raw_scores = model.predict(X_model, raw_score=True)
#             probabilities = expit(
#                 np.asarray(raw_scores, dtype=np.float64)
#             )

#         # Apply fixed threshold
#         y_pred = (probabilities >= THRESHOLD).astype(int)

#         # Calculate metrics
#         tn, fp, fn, tp = confusion_matrix(
#             y_test,
#             y_pred,
#             labels=[0, 1]
#         ).ravel()

#         result = {
#             "Model": model_path.name,
#             "Threshold": THRESHOLD,
#             "Test Samples": len(y_test),
#             "Accuracy": accuracy_score(y_test, y_pred),
#             "Precision": precision_score(
#                 y_test, y_pred, zero_division=0
#             ),
#             "Recall": recall_score(
#                 y_test, y_pred, zero_division=0
#             ),
#             "F1-score": f1_score(
#                 y_test, y_pred, zero_division=0
#             ),
#             "ROC-AUC": roc_auc_score(y_test, probabilities),
#             "TN": tn,
#             "FP": fp,
#             "FN": fn,
#             "TP": tp,
#         }

#         all_results.append(result)

#         # Store predictions for this model
#         prediction_df = pd.DataFrame({
#             "Model": model_path.name,
#             "Actual_Label": y_test.to_numpy(),
#             "Predicted_Label": y_pred,
#             "High_Risk_Probability": probabilities,
#         })

#         all_predictions.append(prediction_df)

#         print(
#             f"Accuracy={result['Accuracy']:.4f}, "
#             f"Precision={result['Precision']:.4f}, "
#             f"Recall={result['Recall']:.4f}, "
#             f"F1={result['F1-score']:.4f}, "
#             f"AUC={result['ROC-AUC']:.4f}, "
#             f"FN={fn}"
#         )

#     except Exception as e:
#         print(f"Could not evaluate {model_path.name}: {e}")

# # ------------------------------------------------------------
# # 5. Save and display combined results
# # ------------------------------------------------------------

# if not all_results:
#     raise RuntimeError(
#         "No models were successfully evaluated. Check model files, "
#         "feature names, and Dataset 2 label encoding."
#     )

# results_df = pd.DataFrame(all_results)

# # Sort by F1-score, highest first
# results_df = results_df.sort_values(
#     by="F1-score",
#     ascending=False
# ).reset_index(drop=True)

# print("\n========== Dataset 2: All LightGBM Models ==========")
# print(results_df.to_string(index=False))

# results_df.to_csv(
#     "Dataset2_All_LightGBM_Model_Results.csv",
#     index=False
# )

# # Save predictions for all models in one file
# predictions_df = pd.concat(all_predictions, ignore_index=True)

# predictions_df.to_csv(
#     "Dataset2_All_LightGBM_Model_Predictions.csv",
#     index=False
# )

# print("\nSaved files:")
# print("- Dataset2_All_LightGBM_Model_Results.csv")
# print("- Dataset2_All_LightGBM_Model_Predictions.csv")


# # ============================================================
# # Evaluate ALL saved LightGBM models on:
# # 1. Original external Dataset 2
# # 2. Dataset 2 after removing rows also present in Dataset 1
# #
# # Additional output:
# # Dataset2_Duplicates_Removed_LightGBM_Test_Results.csv
# # ============================================================

# from pathlib import Path

# import joblib
# import lightgbm as lgb
# import numpy as np
# import pandas as pd

# from scipy.special import expit
# from sklearn.metrics import (
#     accuracy_score,
#     precision_score,
#     recall_score,
#     f1_score,
#     roc_auc_score,
#     confusion_matrix,
# )

# # ------------------------------------------------------------
# # 1. Configuration
# # ------------------------------------------------------------

# DATASET1_PATH = "Dataset_1_processed.csv"  # Change to your Dataset 1 filename
# DATASET2_PATH = "Dataset_2_processed.csv"

# TARGET_COLUMN = "RiskLevel"

# MODEL_DIR = Path("lightgbm_loss_ablation_models")
# THRESHOLD = 0.50

# RESULTS_PATH = "Dataset2_LightGBM_Model_Test_Results.csv"
# PREDICTIONS_PATH = "Dataset2_LightGBM_Model_Predictions.csv"

# DUPLICATES_REMOVED_RESULTS_PATH = (
#     "Dataset2_No_Duplicates_LightGBM_Test_Results.csv"
# )

# LABEL_MAP = {
#     "Low": 0,
#     "High": 1,
# }

# # ------------------------------------------------------------
# # 2. Load and prepare Dataset 2
# # ------------------------------------------------------------

# # ------------------------------------------------------------
# # 2. Load and prepare Dataset 2
# # ------------------------------------------------------------

# df2 = pd.read_csv(DATASET2_PATH)
# df2 = df2.replace([np.inf, -np.inf], np.nan)

# if TARGET_COLUMN not in df2.columns:
#     raise ValueError(
#         f"Target column '{TARGET_COLUMN}' not found in Dataset 2."
#     )

# df2 = df2.dropna(subset=[TARGET_COLUMN]).copy()

# # Map text labels to binary values: Low = 0, High = 1
# labels = df2[TARGET_COLUMN].astype(str).str.strip().str.lower()

# label_map = {
#     "low": 0,
#     "high": 1,
#     "0": 0,
#     "1": 1,
# }

# df2[TARGET_COLUMN] = labels.map(label_map)

# if df2[TARGET_COLUMN].isna().any():
#     unknown_labels = labels[df2[TARGET_COLUMN].isna()].unique()
#     raise ValueError(
#         f"Unrecognized RiskLevel labels: {unknown_labels}. "
#         "Please update label_map."
#     )

# y_test = df2[TARGET_COLUMN].astype(int)

# X_test = df2.drop(columns=[TARGET_COLUMN]).copy()
# X_test = X_test.apply(pd.to_numeric, errors="coerce")

# print("Dataset 2 samples:", len(df2))
# print("Dataset 2 class counts:")
# print(y_test.value_counts().sort_index())

# print("Dataset 2 original samples:", len(df2))
# print("Dataset 2 class counts:")
# print(y_test.value_counts().sort_index())

# # ------------------------------------------------------------
# # 3. Load Dataset 1 and identify overlapping feature rows
# # ------------------------------------------------------------

# # ------------------------------------------------------------
# # 3. Load Dataset 1 and identify overlapping feature rows
# # ------------------------------------------------------------

# df1 = pd.read_csv(DATASET1_PATH)
# df1 = df1.replace([np.inf, -np.inf], np.nan)

# if TARGET_COLUMN not in df1.columns:
#     raise ValueError(
#         f"Target column '{TARGET_COLUMN}' not found in Dataset 1."
#     )

# df1 = df1.dropna(subset=[TARGET_COLUMN]).copy()

# X1 = df1.drop(columns=[TARGET_COLUMN]).copy()
# X1 = X1.apply(pd.to_numeric, errors="coerce")

# # Find feature columns common to both datasets
# common_features = [
#     feature for feature in X1.columns
#     if feature in X_test.columns
# ]

# if not common_features:
#     raise ValueError(
#         "No common feature columns found between Dataset 1 and Dataset 2."
#     )

# # Use the same feature columns and order in both datasets
# X1_common = X1[common_features].copy()
# X2_common = X_test[common_features].copy()

# # Create row keys, treating missing values consistently
# def create_row_keys(X):
#     X_key = X.copy()

#     for column in X_key.columns:
#         X_key[column] = X_key[column].map(
#             lambda value: "<MISSING>" if pd.isna(value) else value
#         )

#     return pd.Series(
#         list(map(tuple, X_key.to_numpy())),
#         index=X_key.index
#     )

# dataset1_keys = set(create_row_keys(X1_common))
# dataset2_keys = create_row_keys(X2_common)

# # Identify Dataset 2 rows that also occur in Dataset 1
# duplicate_mask = dataset2_keys.isin(dataset1_keys)

# # Remove those rows from Dataset 2
# X_test_deduplicated = X_test.loc[~duplicate_mask].copy()
# y_test_deduplicated = y_test.loc[~duplicate_mask].copy()

# print("\n========== Duplicate Removal ==========")
# print("Dataset 1 feature rows:", len(X1_common))
# print("Dataset 2 original rows:", len(X_test))
# print(
#     "Dataset 2 rows also found in Dataset 1:",
#     int(duplicate_mask.sum())
# )
# print(
#     "Dataset 2 rows after duplicate removal:",
#     len(X_test_deduplicated)
# )
# print("Remaining Dataset 2 class counts:")
# print(y_test_deduplicated.value_counts().sort_index())

# if len(X_test_deduplicated) == 0:
#     raise ValueError(
#         "No Dataset 2 rows remain after removing rows also found in Dataset 1."
#     )
    
# # ------------------------------------------------------------
# # 4. Find all saved models
# # ------------------------------------------------------------

# if not MODEL_DIR.exists():
#     raise FileNotFoundError(f"Model folder not found: {MODEL_DIR}")

# model_files = sorted(
#     list(MODEL_DIR.glob("*.pkl")) +
#     list(MODEL_DIR.glob("*.txt"))
# )

# if not model_files:
#     raise FileNotFoundError(
#         f"No .pkl or .txt models found in {MODEL_DIR}"
#     )

# print(f"\nFound {len(model_files)} saved model files.")

# # ------------------------------------------------------------
# # 5. Helper function for predictions
# # ------------------------------------------------------------

# def predict_probabilities(model, model_type, X):
#     """
#     Return positive-class probabilities for a saved LightGBM model.
#     """

#     if model_type == "pkl":
#         objective = model.get_params().get("objective", "binary")

#         # Custom objective models may return raw scores
#         if callable(objective):
#             raw_scores = model.predict(X, raw_score=True)
#             probabilities = expit(
#                 np.asarray(raw_scores, dtype=np.float64)
#             )
#         else:
#             probabilities = model.predict_proba(X)[:, 1]

#     else:
#         # Native .txt files are treated as custom weighted-loss models
#         raw_scores = model.predict(X, raw_score=True)
#         probabilities = expit(
#             np.asarray(raw_scores, dtype=np.float64)
#         )

#     return np.asarray(probabilities, dtype=np.float64)


# # ------------------------------------------------------------
# # 6. Helper function to calculate metrics
# # ------------------------------------------------------------

# def calculate_metrics(y_true, probabilities):
#     """
#     Calculate binary classification metrics using the fixed threshold.
#     """

#     y_true = np.asarray(y_true, dtype=int)
#     probabilities = np.asarray(probabilities, dtype=np.float64)

#     y_pred = (probabilities >= THRESHOLD).astype(int)

#     tn, fp, fn, tp = confusion_matrix(
#         y_true,
#         y_pred,
#         labels=[0, 1]
#     ).ravel()

#     # ROC-AUC requires both classes to be present
#     if len(np.unique(y_true)) == 2:
#         auc = roc_auc_score(y_true, probabilities)
#     else:
#         auc = np.nan

#     metrics = {
#         "Threshold": THRESHOLD,
#         "Test Samples": len(y_true),
#         "Accuracy": accuracy_score(y_true, y_pred),
#         "Precision": precision_score(
#             y_true, y_pred, zero_division=0
#         ),
#         "Recall": recall_score(
#             y_true, y_pred, zero_division=0
#         ),
#         "F1-score": f1_score(
#             y_true, y_pred, zero_division=0
#         ),
#         "ROC-AUC": auc,
#         "TN": tn,
#         "FP": fp,
#         "FN": fn,
#         "TP": tp,
#     }

#     return metrics, y_pred


# # ------------------------------------------------------------
# # 7. Evaluate each model
# # ------------------------------------------------------------

# all_results = []
# all_predictions = []
# duplicates_removed_results = []

# for model_path in model_files:

#     print(f"\nEvaluating: {model_path.name}")

#     try:
#         # Load model
#         if model_path.suffix.lower() == ".pkl":
#             model = joblib.load(model_path)
#             model_type = "pkl"

#         elif model_path.suffix.lower() == ".txt":
#             model = lgb.Booster(model_file=str(model_path))
#             model_type = "txt"

#         else:
#             continue

#         # Determine expected feature names
#         if model_type == "pkl":
#             expected_features = list(model.feature_name_)
#         else:
#             expected_features = list(model.feature_name())

#         missing_features = [
#             col for col in expected_features
#             if col not in X_test.columns
#         ]

#         if missing_features:
#             raise ValueError(
#                 f"Dataset 2 is missing model features: {missing_features}"
#             )

#         # Match the model's expected feature order
#         X_model = X_test[expected_features]
#         X_deduplicated_model = X_test_deduplicated[expected_features]

#         # ----------------------------------------------------
#         # Evaluate on original Dataset 2
#         # ----------------------------------------------------

#         probabilities = predict_probabilities(
#             model, model_type, X_model
#         )

#         result_metrics, y_pred = calculate_metrics(
#             y_test, probabilities
#         )

#         result = {
#             "Model": model_path.name,
#             **result_metrics,
#         }

#         all_results.append(result)

#         # Store original Dataset 2 predictions
#         prediction_df = pd.DataFrame({
#             "Model": model_path.name,
#             "Actual_Label": y_test.to_numpy(),
#             "Predicted_Label": y_pred,
#             "High_Risk_Probability": probabilities,
#         })

#         all_predictions.append(prediction_df)

#         print(
#             "Original Dataset 2: "
#             f"Accuracy={result_metrics['Accuracy']:.4f}, "
#             f"Precision={result_metrics['Precision']:.4f}, "
#             f"Recall={result_metrics['Recall']:.4f}, "
#             f"F1={result_metrics['F1-score']:.4f}, "
#             f"AUC={result_metrics['ROC-AUC']:.4f}, "
#             f"FN={result_metrics['FN']}"
#         )

#         # ----------------------------------------------------
#         # Evaluate on duplicate-removed Dataset 2
#         # ----------------------------------------------------

#         probabilities_deduplicated = predict_probabilities(
#             model,
#             model_type,
#             X_deduplicated_model
#         )

#         deduplicated_metrics, _ = calculate_metrics(
#             y_test_deduplicated,
#             probabilities_deduplicated
#         )

#         duplicates_removed_results.append({
#             "Model": model_path.name,
#             **deduplicated_metrics,
#         })

#         print(
#             "Duplicate-removed Dataset 2: "
#             f"Accuracy={deduplicated_metrics['Accuracy']:.4f}, "
#             f"Precision={deduplicated_metrics['Precision']:.4f}, "
#             f"Recall={deduplicated_metrics['Recall']:.4f}, "
#             f"F1={deduplicated_metrics['F1-score']:.4f}, "
#             f"AUC={deduplicated_metrics['ROC-AUC']:.4f}, "
#             f"FN={deduplicated_metrics['FN']}"
#         )

#     except Exception as e:
#         print(f"Could not evaluate {model_path.name}: {e}")

# # ------------------------------------------------------------
# # 8. Save original Dataset 2 results and predictions
# # ------------------------------------------------------------

# if not all_results:
#     raise RuntimeError(
#         "No models were successfully evaluated. Check model files, "
#         "feature names, and Dataset 2 label encoding."
#     )

# results_df = pd.DataFrame(all_results)

# results_df = results_df.sort_values(
#     by="F1-score",
#     ascending=False
# ).reset_index(drop=True)

# print("\n========== Dataset 2: All LightGBM Models ==========")
# print(results_df.to_string(index=False))

# results_df.to_csv(
#     RESULTS_PATH,
#     index=False
# )

# predictions_df = pd.concat(
#     all_predictions,
#     ignore_index=True
# )

# predictions_df.to_csv(
#     PREDICTIONS_PATH,
#     index=False
# )

# # ------------------------------------------------------------
# # 9. Save duplicate-removed Dataset 2 test results
# # ------------------------------------------------------------

# if not duplicates_removed_results:
#     raise RuntimeError(
#         "No duplicate-removed results were generated."
#     )

# duplicates_removed_df = pd.DataFrame(
#     duplicates_removed_results
# )

# duplicates_removed_df = duplicates_removed_df.sort_values(
#     by="F1-score",
#     ascending=False
# ).reset_index(drop=True)

# print(
#     "\n========== Dataset 2: Duplicate-Removed Test Results =========="
# )
# print(duplicates_removed_df.to_string(index=False))

# duplicates_removed_df.to_csv(
#     DUPLICATES_REMOVED_RESULTS_PATH,
#     index=False
# )

# # ------------------------------------------------------------
# # 10. Report saved files
# # ------------------------------------------------------------

# print("\nSaved files:")
# print(f"- {RESULTS_PATH}")
# print(f"- {PREDICTIONS_PATH}")
# print(f"- {DUPLICATES_REMOVED_RESULTS_PATH}")

# # # ============================================================
# # # Evaluate ALL saved LightGBM models on external Dataset 2
# # # ============================================================

# # from pathlib import Path

# # import joblib
# # import lightgbm as lgb
# # import numpy as np
# # import pandas as pd

# # from scipy.special import expit
# # from sklearn.metrics import (
# #     accuracy_score,
# #     precision_score,
# #     recall_score,
# #     f1_score,
# #     roc_auc_score,
# #     confusion_matrix,
# # )

# # # ------------------------------------------------------------
# # # 1. Configuration
# # # ------------------------------------------------------------

# # DATASET2_PATH = "Dataset_2_processed.csv"
# # TARGET_COLUMN = "RiskLevel"

# # MODEL_DIR = Path("lightgbm_loss_ablation_models")
# # THRESHOLD = 0.50

# # # Adjust if Dataset 2 uses different text labels
# # LABEL_MAP = {
# #     "Low": 0,
# #     "High": 1,
# # }

# # # ------------------------------------------------------------
# # # 2. Load and prepare Dataset 2
# # # ------------------------------------------------------------

# # df = pd.read_csv(DATASET2_PATH)
# # df = df.replace([np.inf, -np.inf], np.nan)

# # if TARGET_COLUMN not in df.columns:
# #     raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

# # df = df.dropna(subset=[TARGET_COLUMN]).copy()

# # # Map text labels to binary values, if necessary
# # if df[TARGET_COLUMN].dtype == object:
# #     original_labels = df[TARGET_COLUMN].astype(str).str.strip()
# #     df[TARGET_COLUMN] = original_labels.map(LABEL_MAP)

# # if df[TARGET_COLUMN].isna().any():
# #     raise ValueError(
# #         "Some labels could not be mapped. Check LABEL_MAP and "
# #         "the labels in Dataset 2."
# #     )

# # LABEL_MAP = {
# #     "Low": 0,
# #     "High": 1,
# # }

# # df[TARGET_COLUMN] = (
# #     df[TARGET_COLUMN].astype(str).str.strip().map(LABEL_MAP)
# # )

# # if df[TARGET_COLUMN].isna().any():
# #     raise ValueError("Unrecognized target labels. Check the labels in Dataset 2.")

# # y_test = df[TARGET_COLUMN].astype(int)
# # X_test = df.drop(columns=[TARGET_COLUMN]).copy()
# # X_test = X_test.apply(pd.to_numeric, errors="coerce")

# # print("Dataset 2 samples:", len(df))
# # print("Dataset 2 class counts:")
# # print(y_test.value_counts().sort_index())

# # # ------------------------------------------------------------
# # # 3. Find all saved models
# # # ------------------------------------------------------------

# # if not MODEL_DIR.exists():
# #     raise FileNotFoundError(f"Model folder not found: {MODEL_DIR}")

# # model_files = sorted(
# #     list(MODEL_DIR.glob("*.pkl")) +
# #     list(MODEL_DIR.glob("*.txt"))
# # )

# # if not model_files:
# #     raise FileNotFoundError(f"No .pkl or .txt models found in {MODEL_DIR}")

# # print(f"\nFound {len(model_files)} saved model files.")

# # # ------------------------------------------------------------
# # # 4. Evaluate each model
# # # ------------------------------------------------------------

# # all_results = []
# # all_predictions = []

# # for model_path in model_files:

# #     print(f"\nEvaluating: {model_path.name}")

# #     try:
# #         # Load model
# #         if model_path.suffix.lower() == ".pkl":
# #             model = joblib.load(model_path)
# #             model_type = "pkl"
# #         elif model_path.suffix.lower() == ".txt":
# #             model = lgb.Booster(model_file=str(model_path))
# #             model_type = "txt"
# #         else:
# #             continue

# #         # Determine expected feature names
# #         if model_type == "pkl":
# #             expected_features = list(model.feature_name_)
# #         else:
# #             expected_features = list(model.feature_name())

# #         missing_features = [
# #             col for col in expected_features if col not in X_test.columns
# #         ]

# #         if missing_features:
# #             raise ValueError(
# #                 f"Dataset 2 is missing features: {missing_features}"
# #             )

# #         # Match the training feature order
# #         X_model = X_test[expected_features]

# #         # Predict positive-class probabilities
# #         if model_type == "pkl":
# #             objective = model.get_params().get("objective", "binary")

# #             # Custom objective models may return raw scores
# #             if callable(objective):
# #                 raw_scores = model.predict(X_model, raw_score=True)
# #                 probabilities = expit(
# #                     np.asarray(raw_scores, dtype=np.float64)
# #                 )
# #             else:
# #                 probabilities = model.predict_proba(X_model)[:, 1]

# #         else:
# #             # Native .txt files are the custom weighted-loss models
# #             raw_scores = model.predict(X_model, raw_score=True)
# #             probabilities = expit(
# #                 np.asarray(raw_scores, dtype=np.float64)
# #             )

# #         # Apply fixed threshold
# #         y_pred = (probabilities >= THRESHOLD).astype(int)

# #         # Calculate metrics
# #         tn, fp, fn, tp = confusion_matrix(
# #             y_test,
# #             y_pred,
# #             labels=[0, 1]
# #         ).ravel()

# #         result = {
# #             "Model": model_path.name,
# #             "Threshold": THRESHOLD,
# #             "Test Samples": len(y_test),
# #             "Accuracy": accuracy_score(y_test, y_pred),
# #             "Precision": precision_score(
# #                 y_test, y_pred, zero_division=0
# #             ),
# #             "Recall": recall_score(
# #                 y_test, y_pred, zero_division=0
# #             ),
# #             "F1-score": f1_score(
# #                 y_test, y_pred, zero_division=0
# #             ),
# #             "ROC-AUC": roc_auc_score(y_test, probabilities),
# #             "TN": tn,
# #             "FP": fp,
# #             "FN": fn,
# #             "TP": tp,
# #         }

# #         all_results.append(result)

# #         # Store predictions for this model
# #         prediction_df = pd.DataFrame({
# #             "Model": model_path.name,
# #             "Actual_Label": y_test.to_numpy(),
# #             "Predicted_Label": y_pred,
# #             "High_Risk_Probability": probabilities,
# #         })

# #         all_predictions.append(prediction_df)

# #         print(
# #             f"Accuracy={result['Accuracy']:.4f}, "
# #             f"Precision={result['Precision']:.4f}, "
# #             f"Recall={result['Recall']:.4f}, "
# #             f"F1={result['F1-score']:.4f}, "
# #             f"AUC={result['ROC-AUC']:.4f}, "
# #             f"FN={fn}"
# #         )

# #     except Exception as e:
# #         print(f"Could not evaluate {model_path.name}: {e}")

# # # ------------------------------------------------------------
# # # 5. Save and display combined results
# # # ------------------------------------------------------------

# # if not all_results:
# #     raise RuntimeError(
# #         "No models were successfully evaluated. Check model files, "
# #         "feature names, and Dataset 2 label encoding."
# #     )

# # results_df = pd.DataFrame(all_results)

# # # Sort by F1-score, highest first
# # results_df = results_df.sort_values(
# #     by="F1-score",
# #     ascending=False
# # ).reset_index(drop=True)

# # print("\n========== Dataset 2: All LightGBM Models ==========")
# # print(results_df.to_string(index=False))

# # results_df.to_csv(
# #     "Dataset2_All_LightGBM_Model_Results.csv",
# #     index=False
# # )

# # # Save predictions for all models in one file
# # predictions_df = pd.concat(all_predictions, ignore_index=True)

# # predictions_df.to_csv(
# #     "Dataset2_All_LightGBM_Model_Predictions.csv",
# #     index=False
# # )

# # print("\nSaved files:")
# # print("- Dataset2_All_LightGBM_Model_Results.csv")
# # print("- Dataset2_All_LightGBM_Model_Predictions.csv")