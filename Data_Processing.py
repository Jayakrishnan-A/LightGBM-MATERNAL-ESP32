import json
from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# 1. Configuration
# =========================================================

DATASETS = {
    "Dataset_1": {
        "file": "Dataset_1.csv",
        "output": "Dataset_1_processed.csv",
        "column_mapping": {
            "Systolic BP": "SystolicBP",
            "Diastolic": "DiastolicBP",
            "Body Temp": "BodyTemp",
            "Heart Rate": "HeartRate",
            "Risk Level": "RiskLevel"
        }
    },
    "Dataset_2": {
        "file": "Dataset_2.csv",
        "output": "Dataset_2_processed.csv",
        "column_mapping": {}
    }
}

OUTPUT_DIR = Path("preprocessed_dataset")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Standard column names and order
STANDARD_COLUMNS = [
    "Age",
    "SystolicBP",
    "DiastolicBP",
    "BS",
    "BodyTemp",
    "HeartRate",
    "RiskLevel"
]

FEATURE_COLUMNS = [
    "Age",
    "SystolicBP",
    "DiastolicBP",
    "BS",
    "BodyTemp",
    "HeartRate"
]

TARGET_COLUMN = "RiskLevel"


# =========================================================
# 2. Helper functions
# =========================================================

def get_label_counts(series):
    """Return label counts without modifying the label values."""
    counts = series.value_counts(dropna=False)
    return {str(label): int(count) for label, count in counts.items()}


def count_infinite_values(df):
    """Count infinite values in numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])

    if numeric_df.empty:
        return 0

    return int(np.isinf(numeric_df.to_numpy()).sum())


# =========================================================
# 3. Process each dataset
# =========================================================

all_statistics = []
detailed_reports = {}

for dataset_name, config in DATASETS.items():

    input_file = config["file"]
    output_file = OUTPUT_DIR / config["output"]
    column_mapping = config["column_mapping"]

    print("\n" + "=" * 70)
    print(f"Processing {dataset_name}")
    print("=" * 70)

    # -----------------------------------------------------
    # Load dataset
    # -----------------------------------------------------

    df = pd.read_csv(input_file)

    initial_rows = len(df)
    initial_columns = len(df.columns)
    initial_shape = list(df.shape)
    initial_column_names = df.columns.tolist()

    # Record initial target counts, if the target column exists
    original_target_name = next(
        (
            old_name for old_name, new_name in column_mapping.items()
            if new_name == TARGET_COLUMN and old_name in df.columns
        ),
        TARGET_COLUMN
    )

    if original_target_name in df.columns:
        initial_label_counts = get_label_counts(df[original_target_name])
    else:
        initial_label_counts = {}

    # -----------------------------------------------------
    # Standardize column headers only
    # -----------------------------------------------------

    df = df.rename(columns=column_mapping)

    # Check required columns
    missing_columns = [
        column for column in STANDARD_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing expected columns in {input_file}: {missing_columns}\n"
            f"Available columns after renaming: {df.columns.tolist()}"
        )

    # Keep the same column names and order in both datasets
    df = df[STANDARD_COLUMNS].copy()

    # -----------------------------------------------------
    # Initial data quality statistics
    # -----------------------------------------------------

    infinite_values_before = count_infinite_values(df)

    # Replace positive and negative infinity with NaN
    df = df.replace([np.inf, -np.inf], np.nan)

    missing_values_before = int(df.isna().sum().sum())
    missing_target_rows = int(df[TARGET_COLUMN].isna().sum())
    missing_feature_values_before = int(
        df[FEATURE_COLUMNS].isna().sum().sum()
    )

    # -----------------------------------------------------
    # Convert feature columns to numeric
    # RiskLevel values are left unchanged
    # -----------------------------------------------------

    non_numeric_values_converted = 0

    for column in FEATURE_COLUMNS:
        non_missing_before = int(df[column].notna().sum())

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        non_numeric_values_converted += (
            non_missing_before - int(df[column].notna().sum())
        )

    # -----------------------------------------------------
    # Remove rows with missing target values
    # No target label mapping or label filtering is performed
    # -----------------------------------------------------

    rows_before_missing_target_removal = len(df)

    df = df.dropna(subset=[TARGET_COLUMN]).copy()

    rows_removed_missing_target = (
        rows_before_missing_target_removal - len(df)
    )

    # -----------------------------------------------------
    # Remove duplicate feature combinations
    # Ignore RiskLevel and retain the first occurrence
    # -----------------------------------------------------

    rows_before_deduplication = len(df)

    duplicate_feature_rows_removed = int(
        df.duplicated(
            subset=FEATURE_COLUMNS,
            keep="first"
        ).sum()
    )

    df = df.drop_duplicates(
        subset=FEATURE_COLUMNS,
        keep="first"
    ).reset_index(drop=True)

    rows_after_deduplication = len(df)

    # -----------------------------------------------------
    # Final statistics
    # -----------------------------------------------------

    final_rows = len(df)
    final_columns = len(df.columns)
    final_shape = list(df.shape)

    missing_values_after = int(df.isna().sum().sum())
    missing_feature_values_after = int(
        df[FEATURE_COLUMNS].isna().sum().sum()
    )

    final_label_counts = get_label_counts(df[TARGET_COLUMN])

    total_rows_removed = initial_rows - final_rows

    percent_rows_removed = (
        100 * total_rows_removed / initial_rows
        if initial_rows else 0
    )

    stats = {
        "Dataset": dataset_name,
        "Input File": input_file,

        "Initial Rows": initial_rows,
        "Initial Columns": initial_columns,
        "Initial Shape": str(initial_shape),

        "Initial Missing Values": missing_values_before,
        "Initial Missing Target Rows": missing_target_rows,
        "Initial Missing Feature Values": missing_feature_values_before,
        "Infinite Values Replaced": infinite_values_before,

        "Rows Removed - Missing Target": rows_removed_missing_target,

        # No label filtering or label mapping is performed
        "Rows Removed - Medium/Excluded Labels": 0,
        "Rows Removed - Unrecognized Labels": 0,

        "Non-numeric Feature Values Converted to NaN":
            non_numeric_values_converted,

        "Duplicate Feature Rows Removed":
            duplicate_feature_rows_removed,

        "Total Rows Removed": total_rows_removed,
        "Percentage Rows Removed": round(percent_rows_removed, 2),

        "Final Rows": final_rows,
        "Final Columns": final_columns,
        "Final Shape": str(final_shape),

        "Final Missing Values": missing_values_after,
        "Final Missing Feature Values": missing_feature_values_after,

        "Final Low-Risk Rows": int(
            df[TARGET_COLUMN].astype(str).str.strip().str.lower().isin(
                ["low", "low risk"]
            ).sum()
        ),
        "Final High-Risk Rows": int(
            df[TARGET_COLUMN].astype(str).str.strip().str.lower().isin(
                ["high", "high risk"]
            ).sum()
        ),

        "Output File": str(output_file)
    }

    # -----------------------------------------------------
    # Save processed dataset
    # -----------------------------------------------------

    df.to_csv(output_file, index=False)

    all_statistics.append(stats)

    detailed_reports[dataset_name] = {
        "input_file": input_file,
        "output_file": str(output_file),
        "original_target_column": original_target_name,
        "standardized_target_column": TARGET_COLUMN,
        "column_mapping_applied": column_mapping,
        "initial_shape": initial_shape,
        "final_shape": final_shape,
        "initial_columns": initial_column_names,
        "final_columns": df.columns.tolist(),
        "initial_label_counts": initial_label_counts,
        "final_label_counts": final_label_counts,
        "statistics": stats
    }

    print("\nInitial label counts:")
    print(initial_label_counts)

    print("\nFinal label counts (values unchanged):")
    print(final_label_counts)

    print("\nDataset statistics:")
    for key, value in stats.items():
        print(f"{key}: {value}")

    print(f"\nSaved processed dataset: {output_file}")


# =========================================================
# 4. Save combined statistics reports
# =========================================================

statistics_df = pd.DataFrame(all_statistics)

statistics_csv = OUTPUT_DIR / "preprocessing_statistics.csv"
statistics_df.to_csv(statistics_csv, index=False)

statistics_json = OUTPUT_DIR / "preprocessing_detailed_report.json"

with open(statistics_json, "w", encoding="utf-8") as file:
    json.dump(
        detailed_reports,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 70)
print("PREPROCESSING COMPLETED")
print("=" * 70)

summary_columns = [
    "Dataset",
    "Initial Rows",
    "Initial Columns",
    "Rows Removed - Missing Target",
    "Duplicate Feature Rows Removed",
    "Total Rows Removed",
    "Final Rows",
    "Final Columns",
    "Final Low-Risk Rows",
    "Final High-Risk Rows"
]

print(statistics_df[summary_columns].to_string(index=False))

print(f"\nStatistics CSV: {statistics_csv}")
print(f"Detailed JSON report: {statistics_json}")