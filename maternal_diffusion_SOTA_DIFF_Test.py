import pandas as pd
import numpy as np
import joblib
import time
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# =========================================================
# 1. Configuration
# =========================================================

DATASET1_PATH = "Dataset_1_processed.csv"
DATASET2_PATH = "Dataset_2_processed.csv"

MODEL_DIR = Path("saved_models")
TARGET_COLUMN = "RiskLevel"
DECISION_THRESHOLD = 0.50

# Excel output files
FULL_RESULTS_XLSX = "dataset2_evaluation.xlsx"
NONOVERLAP_RESULTS_XLSX = "dataset2_nonoverlap_evaluation.xlsx"
OVERLAP_REPORT_XLSX = "test_overlap_report.xlsx"


# =========================================================
# 2. Load and prepare a dataset
# =========================================================

def load_and_prepare_dataset(path, target_column):
    df = pd.read_csv(path)
    df = df.replace([np.inf, -np.inf], np.nan)

    # Remove rows without target labels
    df = df.dropna(subset=[target_column]).copy()

    # Convert labels to binary
    label_map = {
        "Low": 0,
        "High": 1
    }

    df[target_column] = df[target_column].map(label_map)

    # Keep only Low and High records
    df = df.dropna(subset=[target_column]).copy()
    df[target_column] = df[target_column].astype(int)

    # Convert features to numeric
    X = df.drop(columns=[target_column]).copy()
    X = X.apply(pd.to_numeric, errors="coerce")

    y = df[target_column].copy()

    return X, y, df


# =========================================================
# 3. Load Dataset 1 and Dataset 2
# =========================================================

X_dataset1, y_dataset1, df_dataset1 = load_and_prepare_dataset(
    DATASET1_PATH, TARGET_COLUMN
)

X_dataset2, y_dataset2, df_dataset2 = load_and_prepare_dataset(
    DATASET2_PATH, TARGET_COLUMN
)

print("Dataset 1 records:", len(df_dataset1))
print("Dataset 2 records:", len(df_dataset2))


# =========================================================
# 4. Identify feature columns common to both datasets
# =========================================================

common_features = [
    feature for feature in X_dataset1.columns
    if feature in X_dataset2.columns
]

if not common_features:
    raise ValueError("No common feature columns found between Dataset 1 and Dataset 2.")

# Use the same feature order for both datasets
X_dataset1_common = X_dataset1[common_features].copy()
X_dataset2_common = X_dataset2[common_features].copy()

print("Common feature count:", len(common_features))

# Note: If the models were trained using a different feature set,
# the model-evaluation section below will use each model's own
# expected feature names.


# =========================================================
# 5. Find Dataset 2 records that overlap with Dataset 1
# =========================================================

# Use a consistent representation for exact row matching.
# NaN values are replaced with a fixed string so missing values
# in the same feature positions can also match.
def create_row_keys(X):
    X_key = X.copy()

    for column in X_key.columns:
        X_key[column] = X_key[column].map(
            lambda value: "<MISSING>" if pd.isna(value) else value
        )

    return pd.Series(
        list(map(tuple, X_key.to_numpy())),
        index=X.index
    )


dataset1_keys = set(create_row_keys(X_dataset1_common))
dataset2_keys = create_row_keys(X_dataset2_common)

# True means that the Dataset 2 feature row also occurs in Dataset 1
overlap_mask = dataset2_keys.isin(dataset1_keys)

# Dataset 2 records with matching feature rows in Dataset 1
df_dataset2_overlap = df_dataset2.loc[overlap_mask].copy()

# Dataset 2 records whose feature rows do not occur in Dataset 1
df_dataset2_nonoverlap = df_dataset2.loc[~overlap_mask].copy()

# Prepare non-overlapping features and labels
X_dataset2_nonoverlap = X_dataset2.loc[~overlap_mask].copy()
y_dataset2_nonoverlap = y_dataset2.loc[~overlap_mask].copy()

print("\n===== Dataset Overlap Analysis =====")
print("Total Dataset 2 records:", len(df_dataset2))
print("Dataset 2 records matching Dataset 1:", len(df_dataset2_overlap))
print("Dataset 2 non-overlapping records:", len(df_dataset2_nonoverlap))
print(
    "Overlap percentage:",
    round(100 * len(df_dataset2_overlap) / len(df_dataset2), 2),
    "%"
)


# =========================================================
# 6. Evaluation function
# =========================================================

def evaluate_models(X_eval, y_eval, evaluation_name):

    results = []

    model_files = sorted(MODEL_DIR.glob("*.pkl"))

    if not model_files:
        raise FileNotFoundError(
            f"No .pkl models found in folder: {MODEL_DIR.resolve()}"
        )

    print(f"\nEvaluating {len(model_files)} models on: {evaluation_name}")

    for model_path in model_files:

        print("Evaluating:", model_path.name)

        model = joblib.load(model_path)

        # Determine features expected by the saved model
        if hasattr(model, "feature_names_in_"):
            expected_features = list(model.feature_names_in_)

        elif hasattr(model, "named_steps"):
            expected_features = list(
                model.named_steps["classifier"].feature_names_in_
            )

        elif hasattr(model, "booster_"):
            expected_features = list(model.booster_.feature_name())

        else:
            raise ValueError(
                f"Could not determine expected feature names for {model_path.name}"
            )

        # Check for missing features
        missing_features = [
            feature for feature in expected_features
            if feature not in X_eval.columns
        ]

        if missing_features:
            print(
                f"Skipped {model_path.name}; missing features:",
                missing_features
            )
            continue

        # Match training feature order
        X_model_eval = X_eval[expected_features].copy()

        # Predict
        start_time = time.perf_counter()
        probabilities = model.predict_proba(X_model_eval)[:, 1]
        end_time = time.perf_counter()

        inference_time = end_time - start_time
        inference_time_per_sample = inference_time / len(X_model_eval)

        print(f"Total inference time: {inference_time:.6f} seconds")
        print(
            f"Average inference time: "
            f"{inference_time_per_sample * 1000:.6f} ms/sample"
        )

        predictions = (
            probabilities >= DECISION_THRESHOLD
        ).astype(int)

        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            y_eval,
            predictions,
            labels=[0, 1]
        ).ravel()

        result = {
            "Model File": model_path.name,
            "Evaluation": evaluation_name,
            "Records": len(y_eval),
            "Accuracy": accuracy_score(y_eval, predictions),
            "Precision": precision_score(
                y_eval, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_eval, predictions, zero_division=0
            ),
            "F1": f1_score(
                y_eval, predictions, zero_division=0
            ),
            "ROC-AUC": (
                roc_auc_score(y_eval, probabilities)
                if len(np.unique(y_eval)) == 2
                else np.nan
            ),
            "Inference Time (seconds)": inference_time,
            "Inference Time (ms/sample)": inference_time_per_sample * 1000,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        }

        results.append(result)

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        results_df = results_df.sort_values(
            by="F1",
            ascending=False
        )

    return results_df


# =========================================================
# 7. Evaluate on full Dataset 2
# =========================================================

full_results_df = evaluate_models(
    X_dataset2,
    y_dataset2,
    "Full Dataset 2"
)

print("\n===== Full Dataset 2 Results =====")
if full_results_df.empty:
    print("No models were evaluated.")
else:
    print(full_results_df.to_string(index=False))

    full_results_df.to_excel(
        FULL_RESULTS_XLSX,
        index=False
    )

    print("Saved:", FULL_RESULTS_XLSX)


# =========================================================
# 8. Evaluate on non-overlapping Dataset 2 records
# =========================================================

if len(df_dataset2_nonoverlap) == 0:
    print(
        "\nNo non-overlapping Dataset 2 records remain. "
        "Cannot perform the non-overlapping evaluation."
    )

else:
    nonoverlap_results_df = evaluate_models(
        X_dataset2_nonoverlap,
        y_dataset2_nonoverlap,
        "Dataset 2 - Non-overlapping"
    )

    print("\n===== Non-overlapping Dataset 2 Results =====")
    if nonoverlap_results_df.empty:
        print("No models were evaluated.")
    else:
        print(nonoverlap_results_df.to_string(index=False))

        nonoverlap_results_df.to_excel(
            NONOVERLAP_RESULTS_XLSX,
            index=False
        )

        print("Saved:", NONOVERLAP_RESULTS_XLSX)


# =========================================================
# 9. Save overlap report
# =========================================================

overlap_report = pd.DataFrame({
    "Measure": [
        "Dataset 2 total records",
        "Dataset 2 records overlapping with Dataset 1",
        "Dataset 2 non-overlapping records",
        "Overlap percentage",
        "Non-overlap percentage"
    ],
    "Value": [
        len(df_dataset2),
        int(overlap_mask.sum()),
        int((~overlap_mask).sum()),
        round(100 * overlap_mask.mean(), 2),
        round(100 * (~overlap_mask).mean(), 2)
    ]
})

with pd.ExcelWriter(OVERLAP_REPORT_XLSX) as writer:
    overlap_report.to_excel(
        writer,
        sheet_name="Overlap Summary",
        index=False
    )

    df_dataset2_overlap.to_excel(
        writer,
        sheet_name="Overlapping Records",
        index=False
    )

    df_dataset2_nonoverlap.to_excel(
        writer,
        sheet_name="Non-overlapping Records",
        index=False
    )

print("\nSaved overlap report:", OVERLAP_REPORT_XLSX)

# import pandas as pd
# import numpy as np
# import joblib
# from pathlib import Path

# from sklearn.metrics import (
#     accuracy_score,
#     precision_score,
#     recall_score,
#     f1_score,
#     roc_auc_score,
#     confusion_matrix
# )

# # =========================================================
# # 1. Configuration
# # =========================================================

# DATASET2_PATH = "Dataset_2_processed.csv"
# MODEL_DIR = Path("saved_models")
# TARGET_COLUMN = "RiskLevel"
# DECISION_THRESHOLD = 0.50

# # =========================================================
# # 2. Load and prepare Dataset 2
# # =========================================================

# df = pd.read_csv(DATASET2_PATH)
# df = df.replace([np.inf, -np.inf], np.nan)

# # Remove rows without a target label
# df = df.dropna(subset=[TARGET_COLUMN]).copy()

# # Convert labels to binary: Low = 0, High = 1
# label_map = {
#     "Low": 0,
#     "High": 1
# }

# df[TARGET_COLUMN] = df[TARGET_COLUMN].map(label_map)

# # Remove rows with labels other than Low or High
# df = df.dropna(subset=[TARGET_COLUMN]).copy()
# df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

# # Separate features and labels
# X_dataset2 = df.drop(columns=[TARGET_COLUMN]).copy()
# y_dataset2 = df[TARGET_COLUMN].copy()

# # Convert feature columns to numeric
# X_dataset2 = X_dataset2.apply(pd.to_numeric, errors="coerce")

# print("Dataset 2 records for evaluation:", len(df))
# print("Dataset 2 feature count:", X_dataset2.shape[1])
# print("Class counts:")
# print(y_dataset2.value_counts().sort_index())

# # =========================================================
# # 3. Find saved models
# # =========================================================

# model_files = sorted(MODEL_DIR.glob("*.pkl"))

# if not model_files:
#     raise FileNotFoundError(
#         f"No .pkl models found in folder: {MODEL_DIR.resolve()}"
#     )

# print(f"\nFound {len(model_files)} saved models.")

# # =========================================================
# # 4. Evaluate each saved model on the full Dataset 2
# # =========================================================

# results = []

# for model_path in model_files:

#     print(f"\nEvaluating: {model_path.name}")

#     model = joblib.load(model_path)

#     # Get the feature names expected by the saved model
#     if hasattr(model, "feature_names_in_"):
#         expected_features = list(model.feature_names_in_)

#     elif hasattr(model, "named_steps"):
#         # Fallback for sklearn Pipeline
#         expected_features = list(model.named_steps["classifier"].feature_names_in_)

#     elif hasattr(model, "booster_"):
#         # LightGBM fallback
#         expected_features = list(model.booster_.feature_name())

#     else:
#         raise ValueError(
#             f"Could not determine expected feature names for {model_path.name}"
#         )

#     # Check that Dataset 2 contains all required features
#     missing_features = [
#         feature for feature in expected_features
#         if feature not in X_dataset2.columns
#     ]

#     if missing_features:
#         print("Skipped: Dataset 2 is missing features:", missing_features)
#         continue

#     # Keep the exact feature order used during training
#     X_eval = X_dataset2[expected_features].copy()

#     # Predict probabilities and class labels
#     probabilities = model.predict_proba(X_eval)[:, 1]
#     predictions = (probabilities >= DECISION_THRESHOLD).astype(int)

#     # Calculate metrics
#     tn, fp, fn, tp = confusion_matrix(
#         y_dataset2,
#         predictions,
#         labels=[0, 1]
#     ).ravel()

#     result = {
#         "Model File": model_path.name,
#         "Records": len(y_dataset2),
#         "Accuracy": accuracy_score(y_dataset2, predictions),
#         "Precision": precision_score(
#             y_dataset2, predictions, zero_division=0
#         ),
#         "Recall": recall_score(
#             y_dataset2, predictions, zero_division=0
#         ),
#         "F1": f1_score(
#             y_dataset2, predictions, zero_division=0
#         ),
#         "ROC-AUC": roc_auc_score(y_dataset2, probabilities),
#         "TN": tn,
#         "FP": fp,
#         "FN": fn,
#         "TP": tp
#     }

#     results.append(result)

# # =========================================================
# # 5. Save and display results
# # =========================================================

# results_df = pd.DataFrame(results)

# if results_df.empty:
#     print("\nNo models were evaluated. Check feature names in Dataset 2.")
# else:
#     results_df = results_df.sort_values(
#         by="F1",
#         ascending=False
#     )

#     print("\n===== External Evaluation on Full Dataset 2 =====\n")
#     print(results_df.to_string(index=False))

#     results_df.to_csv(
#         "saved_models_dataset2_evaluation.csv",
#         index=False
#     )

#     print(
#         "\nResults saved to: saved_models_dataset2_evaluation.csv"
#     )

# import pandas as pd
# import numpy as np
# import joblib
# from pathlib import Path

# from sklearn.metrics import (
#     accuracy_score,
#     precision_score,
#     recall_score,
#     f1_score,
#     roc_auc_score,
#     confusion_matrix
# )

# # =========================================================
# # 1. Configuration
# # =========================================================

# DATASET1_PATH = "Dataset_1_processed.csv"
# DATASET2_PATH = "Dataset_2_processed.csv"

# MODEL_DIR = Path("saved_models")
# TARGET_COLUMN = "RiskLevel"
# DECISION_THRESHOLD = 0.50

# # Excel output files
# FULL_RESULTS_XLSX = "dataset2_evaluation.xlsx"
# NONOVERLAP_RESULTS_XLSX = "dataset2_nonoverlap_evaluation.xlsx"
# OVERLAP_REPORT_XLSX = "test_overlap_report.xlsx"


# # =========================================================
# # 2. Load and prepare a dataset
# # =========================================================

# def load_and_prepare_dataset(path, target_column):
#     df = pd.read_csv(path)
#     df = df.replace([np.inf, -np.inf], np.nan)

#     # Remove rows without target labels
#     df = df.dropna(subset=[target_column]).copy()

#     # Convert labels to binary
#     label_map = {
#         "Low": 0,
#         "High": 1
#     }

#     df[target_column] = df[target_column].map(label_map)

#     # Keep only Low and High records
#     df = df.dropna(subset=[target_column]).copy()
#     df[target_column] = df[target_column].astype(int)

#     # Convert features to numeric
#     X = df.drop(columns=[target_column]).copy()
#     X = X.apply(pd.to_numeric, errors="coerce")

#     y = df[target_column].copy()

#     return X, y, df


# # =========================================================
# # 3. Load Dataset 1 and Dataset 2
# # =========================================================

# X_dataset1, y_dataset1, df_dataset1 = load_and_prepare_dataset(
#     DATASET1_PATH, TARGET_COLUMN
# )

# X_dataset2, y_dataset2, df_dataset2 = load_and_prepare_dataset(
#     DATASET2_PATH, TARGET_COLUMN
# )

# print("Dataset 1 records:", len(df_dataset1))
# print("Dataset 2 records:", len(df_dataset2))


# # =========================================================
# # 4. Identify feature columns common to both datasets
# # =========================================================

# common_features = [
#     feature for feature in X_dataset1.columns
#     if feature in X_dataset2.columns
# ]

# if not common_features:
#     raise ValueError("No common feature columns found between Dataset 1 and Dataset 2.")

# # Use the same feature order for both datasets
# X_dataset1_common = X_dataset1[common_features].copy()
# X_dataset2_common = X_dataset2[common_features].copy()

# print("Common feature count:", len(common_features))

# # Note: If the models were trained using a different feature set,
# # the model-evaluation section below will use each model's own
# # expected feature names.


# # =========================================================
# # 5. Find Dataset 2 records that overlap with Dataset 1
# # =========================================================

# # Use a consistent representation for exact row matching.
# # NaN values are replaced with a fixed string so missing values
# # in the same feature positions can also match.
# def create_row_keys(X):
#     X_key = X.copy()

#     for column in X_key.columns:
#         X_key[column] = X_key[column].map(
#             lambda value: "<MISSING>" if pd.isna(value) else value
#         )

#     return pd.Series(
#         list(map(tuple, X_key.to_numpy())),
#         index=X.index
#     )


# dataset1_keys = set(create_row_keys(X_dataset1_common))
# dataset2_keys = create_row_keys(X_dataset2_common)

# # True means that the Dataset 2 feature row also occurs in Dataset 1
# overlap_mask = dataset2_keys.isin(dataset1_keys)

# # Dataset 2 records with matching feature rows in Dataset 1
# df_dataset2_overlap = df_dataset2.loc[overlap_mask].copy()

# # Dataset 2 records whose feature rows do not occur in Dataset 1
# df_dataset2_nonoverlap = df_dataset2.loc[~overlap_mask].copy()

# # Prepare non-overlapping features and labels
# X_dataset2_nonoverlap = X_dataset2.loc[~overlap_mask].copy()
# y_dataset2_nonoverlap = y_dataset2.loc[~overlap_mask].copy()

# print("\n===== Dataset Overlap Analysis =====")
# print("Total Dataset 2 records:", len(df_dataset2))
# print("Dataset 2 records matching Dataset 1:", len(df_dataset2_overlap))
# print("Dataset 2 non-overlapping records:", len(df_dataset2_nonoverlap))
# print(
#     "Overlap percentage:",
#     round(100 * len(df_dataset2_overlap) / len(df_dataset2), 2),
#     "%"
# )


# # =========================================================
# # 6. Evaluation function
# # =========================================================

# def evaluate_models(X_eval, y_eval, evaluation_name):

#     results = []

#     model_files = sorted(MODEL_DIR.glob("*.pkl"))

#     if not model_files:
#         raise FileNotFoundError(
#             f"No .pkl models found in folder: {MODEL_DIR.resolve()}"
#         )

#     print(f"\nEvaluating {len(model_files)} models on: {evaluation_name}")

#     for model_path in model_files:

#         print("Evaluating:", model_path.name)

#         model = joblib.load(model_path)

#         # Determine features expected by the saved model
#         if hasattr(model, "feature_names_in_"):
#             expected_features = list(model.feature_names_in_)

#         elif hasattr(model, "named_steps"):
#             expected_features = list(
#                 model.named_steps["classifier"].feature_names_in_
#             )

#         elif hasattr(model, "booster_"):
#             expected_features = list(model.booster_.feature_name())

#         else:
#             raise ValueError(
#                 f"Could not determine expected feature names for {model_path.name}"
#             )

#         # Check for missing features
#         missing_features = [
#             feature for feature in expected_features
#             if feature not in X_eval.columns
#         ]

#         if missing_features:
#             print(
#                 f"Skipped {model_path.name}; missing features:",
#                 missing_features
#             )
#             continue

#         # Match training feature order
#         X_model_eval = X_eval[expected_features].copy()

#         # Predict
#         probabilities = model.predict_proba(X_model_eval)[:, 1]
#         predictions = (
#             probabilities >= DECISION_THRESHOLD
#         ).astype(int)

#         # Confusion matrix
#         tn, fp, fn, tp = confusion_matrix(
#             y_eval,
#             predictions,
#             labels=[0, 1]
#         ).ravel()

#         result = {
#             "Model File": model_path.name,
#             "Evaluation": evaluation_name,
#             "Records": len(y_eval),
#             "Accuracy": accuracy_score(y_eval, predictions),
#             "Precision": precision_score(
#                 y_eval, predictions, zero_division=0
#             ),
#             "Recall": recall_score(
#                 y_eval, predictions, zero_division=0
#             ),
#             "F1": f1_score(
#                 y_eval, predictions, zero_division=0
#             ),
#             "ROC-AUC": (
#                 roc_auc_score(y_eval, probabilities)
#                 if len(np.unique(y_eval)) == 2
#                 else np.nan
#             ),
#             "TN": tn,
#             "FP": fp,
#             "FN": fn,
#             "TP": tp
#         }

#         results.append(result)

#     results_df = pd.DataFrame(results)

#     if not results_df.empty:
#         results_df = results_df.sort_values(
#             by="F1",
#             ascending=False
#         )

#     return results_df


# # =========================================================
# # 7. Evaluate on full Dataset 2
# # =========================================================

# full_results_df = evaluate_models(
#     X_dataset2,
#     y_dataset2,
#     "Full Dataset 2"
# )

# print("\n===== Full Dataset 2 Results =====")
# if full_results_df.empty:
#     print("No models were evaluated.")
# else:
#     print(full_results_df.to_string(index=False))

#     full_results_df.to_excel(
#         FULL_RESULTS_XLSX,
#         index=False
#     )

#     print("Saved:", FULL_RESULTS_XLSX)


# # =========================================================
# # 8. Evaluate on non-overlapping Dataset 2 records
# # =========================================================

# if len(df_dataset2_nonoverlap) == 0:
#     print(
#         "\nNo non-overlapping Dataset 2 records remain. "
#         "Cannot perform the non-overlapping evaluation."
#     )

# else:
#     nonoverlap_results_df = evaluate_models(
#         X_dataset2_nonoverlap,
#         y_dataset2_nonoverlap,
#         "Dataset 2 - Non-overlapping"
#     )

#     print("\n===== Non-overlapping Dataset 2 Results =====")
#     if nonoverlap_results_df.empty:
#         print("No models were evaluated.")
#     else:
#         print(nonoverlap_results_df.to_string(index=False))

#         nonoverlap_results_df.to_excel(
#             NONOVERLAP_RESULTS_XLSX,
#             index=False
#         )

#         print("Saved:", NONOVERLAP_RESULTS_XLSX)


# # =========================================================
# # 9. Save overlap report
# # =========================================================

# overlap_report = pd.DataFrame({
#     "Measure": [
#         "Dataset 2 total records",
#         "Dataset 2 records overlapping with Dataset 1",
#         "Dataset 2 non-overlapping records",
#         "Overlap percentage",
#         "Non-overlap percentage"
#     ],
#     "Value": [
#         len(df_dataset2),
#         int(overlap_mask.sum()),
#         int((~overlap_mask).sum()),
#         round(100 * overlap_mask.mean(), 2),
#         round(100 * (~overlap_mask).mean(), 2)
#     ]
# })

# with pd.ExcelWriter(OVERLAP_REPORT_XLSX) as writer:
#     overlap_report.to_excel(
#         writer,
#         sheet_name="Overlap Summary",
#         index=False
#     )

#     df_dataset2_overlap.to_excel(
#         writer,
#         sheet_name="Overlapping Records",
#         index=False
#     )

#     df_dataset2_nonoverlap.to_excel(
#         writer,
#         sheet_name="Non-overlapping Records",
#         index=False
#     )

# print("\nSaved overlap report:", OVERLAP_REPORT_XLSX)

# # import pandas as pd
# # import numpy as np
# # import joblib
# # from pathlib import Path

# # from sklearn.metrics import (
# #     accuracy_score,
# #     precision_score,
# #     recall_score,
# #     f1_score,
# #     roc_auc_score,
# #     confusion_matrix
# # )

# # # =========================================================
# # # 1. Configuration
# # # =========================================================

# # DATASET2_PATH = "Dataset_2_processed.csv"
# # MODEL_DIR = Path("saved_models")
# # TARGET_COLUMN = "RiskLevel"
# # DECISION_THRESHOLD = 0.50

# # # =========================================================
# # # 2. Load and prepare Dataset 2
# # # =========================================================

# # df = pd.read_csv(DATASET2_PATH)
# # df = df.replace([np.inf, -np.inf], np.nan)

# # # Remove rows without a target label
# # df = df.dropna(subset=[TARGET_COLUMN]).copy()

# # # Convert labels to binary: Low = 0, High = 1
# # label_map = {
# #     "Low": 0,
# #     "High": 1
# # }

# # df[TARGET_COLUMN] = df[TARGET_COLUMN].map(label_map)

# # # Remove rows with labels other than Low or High
# # df = df.dropna(subset=[TARGET_COLUMN]).copy()
# # df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

# # # Separate features and labels
# # X_dataset2 = df.drop(columns=[TARGET_COLUMN]).copy()
# # y_dataset2 = df[TARGET_COLUMN].copy()

# # # Convert feature columns to numeric
# # X_dataset2 = X_dataset2.apply(pd.to_numeric, errors="coerce")

# # print("Dataset 2 records for evaluation:", len(df))
# # print("Dataset 2 feature count:", X_dataset2.shape[1])
# # print("Class counts:")
# # print(y_dataset2.value_counts().sort_index())

# # # =========================================================
# # # 3. Find saved models
# # # =========================================================

# # model_files = sorted(MODEL_DIR.glob("*.pkl"))

# # if not model_files:
# #     raise FileNotFoundError(
# #         f"No .pkl models found in folder: {MODEL_DIR.resolve()}"
# #     )

# # print(f"\nFound {len(model_files)} saved models.")

# # # =========================================================
# # # 4. Evaluate each saved model on the full Dataset 2
# # # =========================================================

# # results = []

# # for model_path in model_files:

# #     print(f"\nEvaluating: {model_path.name}")

# #     model = joblib.load(model_path)

# #     # Get the feature names expected by the saved model
# #     if hasattr(model, "feature_names_in_"):
# #         expected_features = list(model.feature_names_in_)

# #     elif hasattr(model, "named_steps"):
# #         # Fallback for sklearn Pipeline
# #         expected_features = list(model.named_steps["classifier"].feature_names_in_)

# #     elif hasattr(model, "booster_"):
# #         # LightGBM fallback
# #         expected_features = list(model.booster_.feature_name())

# #     else:
# #         raise ValueError(
# #             f"Could not determine expected feature names for {model_path.name}"
# #         )

# #     # Check that Dataset 2 contains all required features
# #     missing_features = [
# #         feature for feature in expected_features
# #         if feature not in X_dataset2.columns
# #     ]

# #     if missing_features:
# #         print("Skipped: Dataset 2 is missing features:", missing_features)
# #         continue

# #     # Keep the exact feature order used during training
# #     X_eval = X_dataset2[expected_features].copy()

# #     # Predict probabilities and class labels
# #     probabilities = model.predict_proba(X_eval)[:, 1]
# #     predictions = (probabilities >= DECISION_THRESHOLD).astype(int)

# #     # Calculate metrics
# #     tn, fp, fn, tp = confusion_matrix(
# #         y_dataset2,
# #         predictions,
# #         labels=[0, 1]
# #     ).ravel()

# #     result = {
# #         "Model File": model_path.name,
# #         "Records": len(y_dataset2),
# #         "Accuracy": accuracy_score(y_dataset2, predictions),
# #         "Precision": precision_score(
# #             y_dataset2, predictions, zero_division=0
# #         ),
# #         "Recall": recall_score(
# #             y_dataset2, predictions, zero_division=0
# #         ),
# #         "F1": f1_score(
# #             y_dataset2, predictions, zero_division=0
# #         ),
# #         "ROC-AUC": roc_auc_score(y_dataset2, probabilities),
# #         "TN": tn,
# #         "FP": fp,
# #         "FN": fn,
# #         "TP": tp
# #     }

# #     results.append(result)

# # # =========================================================
# # # 5. Save and display results
# # # =========================================================

# # results_df = pd.DataFrame(results)

# # if results_df.empty:
# #     print("\nNo models were evaluated. Check feature names in Dataset 2.")
# # else:
# #     results_df = results_df.sort_values(
# #         by="F1",
# #         ascending=False
# #     )

# #     print("\n===== External Evaluation on Full Dataset 2 =====\n")
# #     print(results_df.to_string(index=False))

# #     results_df.to_csv(
# #         "saved_models_dataset2_evaluation.csv",
# #         index=False
# #     )

# #     print(
# #         "\nResults saved to: saved_models_dataset2_evaluation.csv"
# #     )