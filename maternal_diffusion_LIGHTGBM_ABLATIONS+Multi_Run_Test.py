"""
Evaluate saved LightGBM ablation models on the independent Dataset 2.

Expected folder structure:

Project_Folder/
│
├── Dataset_1_processed.csv
├── Dataset_2_processed.csv
│
└── LightGBM_50pct_DDPM_Ablation/
    └── ablation_models/
        ├── Full_Model_Repeated_*.txt
        ├── Ablation_1_Single_*.txt
        ├── Ablation_2_Single_*.txt
        └── Ablation_3_Single_*.txt
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
)

from scipy.special import expit
from lightgbm import Booster


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

DATASET1_PATH = Path("Dataset_1_processed.csv")
DATASET2_PATH = Path("Dataset_2_processed.csv")

OUTPUT_DIR = Path("LightGBM_50pct_DDPM_Ablation")
MODEL_DIR = OUTPUT_DIR / "ablation_models"

TARGET_COLUMN = "RiskLevel"

SPLIT_RANDOM_STATE = 42
TEST_SIZE = 0.10
VALIDATION_FRACTION_OF_TRAINVAL = 2 / 9

DECISION_THRESHOLD = 0.50

RESULTS_XLSX = OUTPUT_DIR / "Dataset2_External_Evaluation.xlsx"

PREDICTIONS_CSV = OUTPUT_DIR / "Dataset2_External_Predictions.csv"

CONFUSION_CSV = OUTPUT_DIR / "Dataset2_External_Confusion_Matrices.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LABEL NORMALIZATION
# ============================================================

def normalize_binary_label(value):

    if pd.isna(value):
        return np.nan

    if isinstance(value, (int, np.integer, float, np.floating)):

        if float(value) == 0:
            return 0

        if float(value) == 1:
            return 1

        return np.nan

    label = str(value).strip().lower()

    label = re.sub(r"[_\-]+", " ", label)
    label = re.sub(r"\s+", " ", label)

    if label in {"low", "low risk", "0"}:
        return 0

    if label in {"high", "high risk", "1"}:
        return 1

    # Medium-risk and other labels are excluded.
    return np.nan


# ============================================================
# 3. DATASET CLEANING
# ============================================================

def load_and_clean_dataset(path, target_column):

    df = pd.read_csv(path)

    df = df.replace([np.inf, -np.inf], np.nan)

    if target_column not in df.columns:

        raise ValueError(
            f"Target column '{target_column}' not found in {path}"
        )

    df = df.dropna(subset=[target_column]).copy()

    df[target_column] = df[target_column].map(
        normalize_binary_label
    )

    df = df.dropna(subset=[target_column]).copy()

    df[target_column] = df[target_column].astype(int)

    feature_cols = [
        c for c in df.columns
        if c != target_column
    ]

    df[feature_cols] = df[feature_cols].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Remove duplicate feature rows.
    duplicate_count = int(
        df.duplicated(
            subset=feature_cols,
            keep="first"
        ).sum()
    )

    df = df.drop_duplicates(
        subset=feature_cols,
        keep="first"
    ).reset_index(drop=True)

    print(f"\n{path}")

    print("Cleaned shape:", df.shape)

    print("Duplicate feature rows removed:", duplicate_count)

    print(
        "Class counts (0=Low, 1=High):",
        df[target_column].value_counts().sort_index().to_dict()
    )

    return df, feature_cols


def row_key(values):

    key = []

    for value in values:

        if pd.isna(value):
            key.append("__MISSING__")

        else:
            key.append(float(value))

    return tuple(key)


# ============================================================
# 4. RECONSTRUCT DATASET 1 TRAINING SPLIT
# ============================================================

if not DATASET1_PATH.exists():
    raise FileNotFoundError(
        f"Dataset 1 not found: {DATASET1_PATH}"
    )

if not DATASET2_PATH.exists():
    raise FileNotFoundError(
        f"Dataset 2 not found: {DATASET2_PATH}"
    )

if not MODEL_DIR.exists():
    raise FileNotFoundError(
        f"Model directory not found: {MODEL_DIR}"
    )


df1, feature_columns = load_and_clean_dataset(
    DATASET1_PATH,
    TARGET_COLUMN
)

X1 = df1[feature_columns].copy()

y1 = df1[TARGET_COLUMN].astype(int).copy()


# Reproduce the exact stratified split used during training.

X_trainval, X_test1, y_trainval, y_test1 = train_test_split(

    X1,
    y1,

    test_size=TEST_SIZE,

    stratify=y1,

    random_state=SPLIT_RANDOM_STATE
)


X_train, X_val, y_train, y_val = train_test_split(

    X_trainval,
    y_trainval,

    test_size=VALIDATION_FRACTION_OF_TRAINVAL,

    stratify=y_trainval,

    random_state=SPLIT_RANDOM_STATE
)


# Reconstruct training-only median imputation.

imputer = SimpleImputer(strategy="median")

imputer.fit(X_train)


print("\nDataset 1 split reconstruction:")

print("Training samples:", len(X_train))

print("Validation samples:", len(X_val))

print("Dataset 1 test samples:", len(X_test1))


# ============================================================
# 5. LOAD AND PREPARE DATASET 2
# ============================================================

df2, dataset2_columns = load_and_clean_dataset(
    DATASET2_PATH,
    TARGET_COLUMN
)


missing_features = [

    col for col in feature_columns
    if col not in df2.columns

]


if missing_features:

    raise ValueError(
        "Dataset 2 is missing required features: "
        + ", ".join(missing_features)
    )


# Use exactly the same feature columns and order as Dataset 1.

X2_raw = df2[feature_columns].copy()

y2 = df2[TARGET_COLUMN].astype(int).to_numpy()


# ============================================================
# 6. REMOVE DATASET 1 / DATASET 2 OVERLAPPING RECORDS
# ============================================================

# Create exact feature-row keys for Dataset 1.

dataset1_keys = {

    row_key(row)

    for row in X1[feature_columns].itertuples(
        index=False,
        name=None
    )

}


# Create feature-row keys for Dataset 2.

dataset2_keys = [

    row_key(row)

    for row in X2_raw[feature_columns].itertuples(
        index=False,
        name=None
    )

]


overlap_mask = np.array([

    key in dataset1_keys

    for key in dataset2_keys

])


n_overlap = int(overlap_mask.sum())


# Retain only independent Dataset 2 samples.

keep_mask = ~overlap_mask

X2_nonoverlap = X2_raw.loc[keep_mask].copy()

y2_nonoverlap = y2[keep_mask]


print("\nDataset 2 overlap handling:")

print(
    "Dataset 2 samples before overlap removal:",
    len(df2)
)

print(
    "Overlapping samples removed:",
    n_overlap
)

print(
    "Independent Dataset 2 samples retained:",
    len(X2_nonoverlap)
)

print(
    "Retained class distribution:",
    pd.Series(y2_nonoverlap).value_counts().sort_index().to_dict()
)


if len(X2_nonoverlap) == 0:

    raise ValueError(
        "No Dataset 2 samples remain after overlap removal."
    )


if len(np.unique(y2_nonoverlap)) < 2:

    raise ValueError(
        "Dataset 2 must contain both low-risk and high-risk "
        "samples to calculate ROC-AUC."
    )


# Apply the Dataset 1 training-only imputer.
# Do NOT fit the imputer on Dataset 2.

X2_eval = pd.DataFrame(

    imputer.transform(X2_nonoverlap),

    columns=feature_columns,

    index=X2_nonoverlap.index

)


# ============================================================
# 7. IDENTIFY MODEL CONFIGURATIONS
# ============================================================

def describe_model(model_path):

    name = model_path.name.lower()

    if name.startswith("full_model_repeated_"):

        config = (
            "Proposed: 50% DDPM + weighted BCE "
            "(alpha=3, beta=2)"
        )

        run_group = "Proposed repeated run"

        uses_custom_loss = True


    elif name.startswith("ablation_1_single_"):

        config = (
            "Ablation 1: No diffusion + standard binary loss"
        )

        run_group = "Ablation 1"

        uses_custom_loss = False


    elif name.startswith("ablation_2_single_"):

        config = (
            "Ablation 2: No diffusion + weighted BCE "
            "(alpha=3, beta=2)"
        )

        run_group = "Ablation 2"

        uses_custom_loss = True


    elif name.startswith("ablation_3_single_"):

        config = (
            "Ablation 3: 50% DDPM + standard binary loss"
        )

        run_group = "Ablation 3"

        uses_custom_loss = False


    else:

        config = "Unrecognized model configuration"

        run_group = "Unrecognized"

        uses_custom_loss = (
            "weighted_loss" in name
            or "weighted_bce" in name
        )


    return config, run_group, uses_custom_loss


# ============================================================
# 8. PREDICTION FUNCTION
# ============================================================

def predict_probabilities(
    booster,
    X,
    uses_custom_loss
):

    if uses_custom_loss:

        # Custom weighted-BCE objective:
        # LightGBM returns raw scores.

        raw_scores = booster.predict(
            X,
            raw_score=True
        )

        probabilities = expit(
            np.asarray(raw_scores, dtype=float)
        )


    else:

        # Standard binary objective:
        # LightGBM returns probabilities.

        probabilities = booster.predict(
            X,
            raw_score=False
        )


    return np.clip(
        np.asarray(probabilities, dtype=float),
        0.0,
        1.0
    )


# ============================================================
# 9. LOAD AND EVALUATE ALL SAVED MODELS
# ============================================================

model_files = sorted(
    MODEL_DIR.glob("*.txt")
)


if not model_files:

    raise FileNotFoundError(
        f"No LightGBM .txt models found in {MODEL_DIR}"
    )


result_rows = []

prediction_rows = []

confusion_rows = []


for model_path in model_files:

    config, run_group, uses_custom_loss = describe_model(
        model_path
    )

    print("\nEvaluating:", model_path.name)

    booster = Booster(
        model_file=str(model_path)
    )


    # Check feature names and ordering.

    model_features = booster.feature_name()

    if model_features and model_features != feature_columns:

        if set(model_features) != set(feature_columns):

            raise ValueError(
                f"Feature mismatch in {model_path.name}"
            )

        X_model = X2_eval[model_features]

    else:

        X_model = X2_eval


    # Predict probabilities.

    probabilities = predict_probabilities(

        booster,

        X_model,

        uses_custom_loss

    )


    # Apply decision threshold.

    predictions = (
        probabilities >= DECISION_THRESHOLD
    ).astype(int)


    # Confusion matrix.

    tn, fp, fn, tp = confusion_matrix(

        y2_nonoverlap,

        predictions,

        labels=[0, 1]

    ).ravel()


    # Calculate evaluation metrics.

    metrics = {

        "Accuracy": accuracy_score(
            y2_nonoverlap,
            predictions
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            y2_nonoverlap,
            predictions
        ),

        "Precision": precision_score(
            y2_nonoverlap,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y2_nonoverlap,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y2_nonoverlap,
            predictions,
            zero_division=0
        ),

        "Macro Precision": precision_score(
            y2_nonoverlap,
            predictions,
            average="macro",
            zero_division=0
        ),

        "Macro Recall": recall_score(
            y2_nonoverlap,
            predictions,
            average="macro",
            zero_division=0
        ),

        "Macro F1": f1_score(
            y2_nonoverlap,
            predictions,
            average="macro",
            zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            y2_nonoverlap,
            probabilities
        ),

        "TN": int(tn),

        "FP": int(fp),

        "FN": int(fn),

        "TP": int(tp),

    }


    result_rows.append({

        "Run Group": run_group,

        "Configuration": config,

        "Model File": model_path.name,

        "Custom Loss Output Converted Using Sigmoid":
            uses_custom_loss,

        "Dataset 2 Samples": len(y2_nonoverlap),

        **metrics

    })


    confusion_rows.append({

        "Run Group": run_group,

        "Configuration": config,

        "Model File": model_path.name,

        "TN": int(tn),

        "FP": int(fp),

        "FN": int(fn),

        "TP": int(tp)

    })


    # Save individual predictions.

    for row_index, (actual, probability, predicted) in enumerate(

        zip(
            y2_nonoverlap,
            probabilities,
            predictions
        )

    ):

        prediction_rows.append({

            "Model File": model_path.name,

            "Run Group": run_group,

            "Configuration": config,

            "Dataset2_Original_Index":
                X2_nonoverlap.index[row_index],

            "Actual_Label": int(actual),

            "Predicted_Probability": float(probability),

            "Predicted_Label": int(predicted)

        })


    print(

        f"Samples={len(y2_nonoverlap)} | "

        f"Accuracy={metrics['Accuracy']:.4f} | "

        f"Precision={metrics['Precision']:.4f} | "

        f"Recall={metrics['Recall']:.4f} | "

        f"F1={metrics['F1']:.4f} | "

        f"AUC={metrics['ROC-AUC']:.4f}"

    )


    print(

        "Confusion Matrix [[TN, FP], [FN, TP]]:",

        [[tn, fp], [fn, tp]]

    )


# ============================================================
# 10. CREATE RESULT DATAFRAMES
# ============================================================

results_df = pd.DataFrame(result_rows)

predictions_df = pd.DataFrame(prediction_rows)

confusion_df = pd.DataFrame(confusion_rows)


# ============================================================
# 11. PROPOSED MODEL MEAN AND STANDARD DEVIATION
# ============================================================

proposed_df = results_df[

    results_df["Run Group"] == "Proposed repeated run"

].copy()


summary_rows = []


summary_metrics = [

    "Accuracy",

    "Balanced Accuracy",

    "Precision",

    "Recall",

    "F1",

    "Macro Precision",

    "Macro Recall",

    "Macro F1",

    "ROC-AUC"

]


if not proposed_df.empty:

    for metric in summary_metrics:

        values = proposed_df[metric].astype(float)

        summary_rows.append({

            "Configuration":
                "Proposed: 50% DDPM + weighted BCE",

            "Metric": metric,

            "Mean": values.mean(),

            "SD": (
                values.std(ddof=1)
                if len(values) > 1
                else np.nan
            ),

            "Number of Runs": len(values)

        })


summary_df = pd.DataFrame(summary_rows)


# ============================================================
# 12. SAVE RESULTS TO EXCEL
# ============================================================

with pd.ExcelWriter(
    RESULTS_XLSX,
    engine="openpyxl"
) as writer:


    results_df.to_excel(

        writer,

        sheet_name="Dataset2_Per_Model",

        index=False

    )


    confusion_df.to_excel(

        writer,

        sheet_name="Confusion_Matrices",

        index=False

    )


    predictions_df.to_excel(

        writer,

        sheet_name="Predictions",

        index=False

    )


    summary_df.to_excel(

        writer,

        sheet_name="Proposed_Mean_SD",

        index=False

    )


    # Evaluation setup information.

    setup_df = pd.DataFrame([

        ["Dataset 1", str(DATASET1_PATH)],

        ["Dataset 2", str(DATASET2_PATH)],

        ["Model directory", str(MODEL_DIR)],

        [
            "Dataset 1 split",
            "Stratified 70:20:10; random_state=42"
        ],

        [
            "Imputation",
            "Median; fitted on Dataset 1 training split only"
        ],

        [
            "Overlap removal",
            "Exact feature-row matches against cleaned Dataset 1"
        ],

        [
            "Dataset 2 retained samples",
            len(X2_eval)
        ],

        [
            "Dataset 2 overlapping rows removed",
            n_overlap
        ],

        [
            "Decision threshold",
            DECISION_THRESHOLD
        ],

        [
            "Positive class",
            "High risk (label 1)"
        ],

        [
            "Custom objective prediction",
            "Raw score transformed using sigmoid"
        ]

    ], columns=["Setting", "Value"])


    setup_df.to_excel(

        writer,

        sheet_name="Evaluation_Setup",

        index=False

    )


    # Excel formatting.

    for ws in writer.book.worksheets:

        ws.freeze_panes = "A2"

        ws.auto_filter.ref = ws.dimensions

        for col_cells in ws.columns:

            max_len = max(

                len(str(cell.value))
                if cell.value is not None
                else 0

                for cell in col_cells

            )

            ws.column_dimensions[
                col_cells[0].column_letter
            ].width = min(
                max(max_len + 2, 12),
                45
            )


# ============================================================
# 13. SAVE CSV FILES
# ============================================================

predictions_df.to_csv(
    PREDICTIONS_CSV,
    index=False
)


confusion_df.to_csv(
    CONFUSION_CSV,
    index=False
)


# ============================================================
# 14. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 80)

print("EXTERNAL DATASET 2 EVALUATION COMPLETED")

print("=" * 80)


print("\nModels evaluated:", len(model_files))

print("Independent Dataset 2 samples:", len(X2_eval))

print("Overlapping samples removed:", n_overlap)


print("\nPER-MODEL RESULTS:")


print(

    results_df[

        [

            "Run Group",

            "Configuration",

            "Accuracy",

            "Precision",

            "Recall",

            "F1",

            "ROC-AUC",

            "TN",

            "FP",

            "FN",

            "TP"

        ]

    ].to_string(index=False)

)


print("\nOUTPUT FILES:")

print("Excel results:", RESULTS_XLSX.resolve())

print("Predictions CSV:", PREDICTIONS_CSV.resolve())

print("Confusion matrices CSV:", CONFUSION_CSV.resolve())


print("\nAll evaluations completed successfully.")