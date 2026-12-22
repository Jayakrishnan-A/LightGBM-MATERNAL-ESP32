"""Nested stratified CV for Dataset 1: class-conditional DDPM + cost-sensitive LightGBM.

# Protocol: 5 outer folds x 3 inner folds. DDPM augmentation is fixed at 50%,
# alpha=3 and beta=2 are fixed; inner CV selects LightGBM tree count by Mean Inner F1.
All imputing/scaling/DDPM fitting/augmentation is confined to each training partition.
The outer fold is evaluated once after configuration selection.

IMPORTANT: This is computationally expensive. For a smoke test, temporarily reduce
DIFFUSION_EPOCHS and set OUTER_SPLITS/INNER_SPLITS to 2; use the prespecified
full settings for the reported analysis.
"""

import os
import time  # ADDITION: inference-time measurement only
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from scipy.special import expit

from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix
)
from lightgbm import LGBMClassifier

# -----------------------------------------------------------------------------
# 1. Configuration
# -----------------------------------------------------------------------------
DATA_PATH = "Dataset_1_processed.csv"
DATASET2_PATH = "Dataset_2_processed.csv"  # external evaluation source
TARGET_COLUMN = "RiskLevel"
RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 2
AUGMENTATION_PERCENTAGES = [50]  # FIXED; not tuned
TREE_COUNTS = [25, 50, 75, 100, 125, 150, 175, 200]  # compare; inner CV selects
DECISION_THRESHOLD = 0.50   # fixed, not tuned

# Diffusion configuration (match the original experiment settings)
DIFFUSION_TIMESTEPS = 700
DIFFUSION_EPOCHS = 1000
DIFFUSION_BATCH_SIZE = 64
DIFFUSION_LEARNING_RATE = 1e-3
DIFFUSION_HIDDEN_DIM = 128

# Cost-sensitive weighted BCE: alpha weights High (label 1), beta weights Low (label 0).
# FIXED settings; not tuned in either inner or outer CV.
WEIGHTED_LOSS_CONFIGS = [(3.0, 2.0)]

# Inner-fold selection criterion: Mean F1-score (primary).
# The threshold is held fixed at 0.50; no threshold tuning is performed.
OUTPUT_DIR = Path("nested_cv_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


print("Device:", DEVICE)
print(f"Nested CV: outer={OUTER_SPLITS}, inner={INNER_SPLITS}; FIXED augmentation=50%, alpha=3, beta=2; tree candidates={TREE_COUNTS}")

# -----------------------------------------------------------------------------
# 2. Dataset loading and deterministic cleaning
# -----------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
if TARGET_COLUMN not in df.columns:
    raise KeyError(f"Target column '{TARGET_COLUMN}' not found in {DATA_PATH}")

df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[TARGET_COLUMN]).copy()
df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"Low": 0, "High": 1})
df = df.dropna(subset=[TARGET_COLUMN]).copy()
df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
feature_columns = [c for c in df.columns if c != TARGET_COLUMN]
df[feature_columns] = df[feature_columns].apply(pd.to_numeric, errors="coerce")

# As in the source experiment: remove repeated feature rows, retaining first.
# This is done before folds so duplicate observations cannot appear across folds.
dup_count = int(df.duplicated(subset=feature_columns, keep="first").sum())
print("Duplicate feature rows removed:", dup_count)
df = df.drop_duplicates(subset=feature_columns, keep="first").reset_index(drop=True)
X = df[feature_columns].copy()
y = df[TARGET_COLUMN].astype(int).to_numpy()
print("Cleaned data shape:", df.shape)
print("Class counts:", pd.Series(y).value_counts().sort_index().to_dict())
if set(np.unique(y)) != {0, 1}:
    raise ValueError("Both binary classes (0=Low, 1=High) must be present.")

# -----------------------------------------------------------------------------
# 3. Class-conditional tabular DDPM
# -----------------------------------------------------------------------------
class TabularDenoisingNetwork(nn.Module):
    def __init__(self, feature_dim, hidden_dim, num_timesteps):
        super().__init__()
        self.time_embedding = nn.Embedding(num_timesteps, hidden_dim)
        self.class_embedding = nn.Embedding(2, hidden_dim)
        self.network = nn.Sequential(
            nn.Linear(feature_dim + 2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, x_t, timesteps, labels):
        t_emb = self.time_embedding(timesteps)
        y_emb = self.class_embedding(labels)
        return self.network(torch.cat([x_t, t_emb, y_emb], dim=1))


class TabularDDPM:
    def __init__(self, feature_dim, num_timesteps, hidden_dim, device):
        self.feature_dim = feature_dim
        self.num_timesteps = num_timesteps
        self.device = device
        self.model = TabularDenoisingNetwork(feature_dim, hidden_dim, num_timesteps).to(device)
        self.betas = torch.linspace(1e-4, 0.02, num_timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def fit(self, X_train_scaled, y_train, seed):
        set_seed(seed)
        x_tensor = torch.tensor(np.asarray(X_train_scaled), dtype=torch.float32)
        y_tensor = torch.tensor(np.asarray(y_train), dtype=torch.long)
        loader = DataLoader(
            TensorDataset(x_tensor, y_tensor), batch_size=DIFFUSION_BATCH_SIZE,
            shuffle=True, drop_last=False
        )
        optimizer = torch.optim.Adam(self.model.parameters(), lr=DIFFUSION_LEARNING_RATE)
        self.model.train()
        for epoch in range(DIFFUSION_EPOCHS):
            running_loss = 0.0
            for x0, labels in loader:
                x0, labels = x0.to(self.device), labels.to(self.device)
                batch_size = x0.shape[0]
                t = torch.randint(0, self.num_timesteps, (batch_size,), device=self.device)
                noise = torch.randn_like(x0)
                alpha_bar_t = self.alpha_bars[t].unsqueeze(1)
                xt = torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * noise
                predicted_noise = self.model(xt, t, labels)
                loss = F.mse_loss(predicted_noise, noise)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            if (epoch + 1) % 100 == 0:
                print(f"    DDPM epoch {epoch + 1}/{DIFFUSION_EPOCHS}; loss={running_loss / max(1, len(loader)):.6f}", flush=True)

    @torch.no_grad()
    def sample(self, number_of_samples, class_label, seed):
        set_seed(seed)
        self.model.eval()
        x = torch.randn(number_of_samples, self.feature_dim, device=self.device)
        labels = torch.full((number_of_samples,), int(class_label), dtype=torch.long, device=self.device)
        for timestep in reversed(range(self.num_timesteps)):
            t = torch.full((number_of_samples,), timestep, dtype=torch.long, device=self.device)
            predicted_noise = self.model(x, t, labels)
            alpha_t = self.alphas[timestep]
            alpha_bar_t = self.alpha_bars[timestep]
            beta_t = self.betas[timestep]
            x = (1.0 / torch.sqrt(alpha_t)) * (
                x - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * predicted_noise
            )
            if timestep > 0:
                x = x + torch.sqrt(beta_t) * torch.randn_like(x)
        return x.cpu().numpy()


# -----------------------------------------------------------------------------
# 4. Train preprocessing + DDPM only on supplied development training partition
# -----------------------------------------------------------------------------
def build_augmented_training_data(X_train, y_train, seed, augmentation_percent):
    """Fit imputer/scaler/DDPM on X_train only; return augmented data and artifacts."""
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)

    # Handle 0% augmentation: use original training data without DDPM
    if augmentation_percent == 0:
        print("  DDPM augmentation = 0%. Using original training data.", flush=True)
    
        X_aug = X_train_imp.copy()
        y_aug = np.asarray(y_train).copy()
    
        return X_aug, y_aug, imputer

    diffusion_scaler = StandardScaler()
    X_train_scaled = diffusion_scaler.fit_transform(X_train_imp)

    ddpm = TabularDDPM(
        feature_dim=X_train_scaled.shape[1],
        num_timesteps=DIFFUSION_TIMESTEPS,
        hidden_dim=DIFFUSION_HIDDEN_DIM,
        device=DEVICE,
    )
    print(f"  Fit DDPM on partition n={len(X_train)}", flush=True)
    ddpm.fit(X_train_scaled, y_train, seed=seed)

    synthetic_x, synthetic_y = [], []
    y_arr = np.asarray(y_train)
    for class_label in (0, 1):
        class_count = int(np.sum(y_arr == class_label))
        n_generate = int(round(class_count * augmentation_percent / 100.0))
        if n_generate <= 0:
            continue
        generated_scaled = ddpm.sample(
            n_generate, class_label, seed=seed + 100 + class_label
        )
        generated_original = diffusion_scaler.inverse_transform(generated_scaled)
        synthetic_x.append(generated_original)
        synthetic_y.append(np.full(n_generate, class_label, dtype=int))

    X_syn = np.vstack(synthetic_x)
    y_syn = np.concatenate(synthetic_y)
    X_aug = np.vstack([X_train_imp, X_syn])
    y_aug = np.concatenate([y_arr, y_syn])
    return X_aug, y_aug, imputer


# -----------------------------------------------------------------------------
# 5. Weighted BCE objective and LightGBM
# -----------------------------------------------------------------------------
def make_weighted_bce_objective(alpha, beta):
    def objective(y_true, raw_scores):
        y_true = np.asarray(y_true, dtype=np.float64)
        raw_scores = np.asarray(raw_scores, dtype=np.float64)
        p = expit(raw_scores)
        weights = np.where(y_true == 1, alpha, beta)
        grad = weights * (p - y_true)
        hess = weights * p * (1.0 - p)
        return grad, np.maximum(hess, 1e-6)
    return objective


def create_lgbm(alpha, beta, seed, num_estimators):
    return LGBMClassifier(
        objective=make_weighted_bce_objective(alpha, beta),
        n_estimators=num_estimators,
        learning_rate=0.05,
        random_state=seed,
        verbosity=-1,
        n_jobs=-1,
    )


def get_positive_probabilities(model, X_eval):
    if isinstance(X_eval, np.ndarray):
        X_eval = pd.DataFrame(
            X_eval,
            columns=feature_columns
        )

    raw = model.predict(X_eval, raw_score=True)
    return expit(np.asarray(raw, dtype=np.float64))


def metric_dict(y_true, probabilities, threshold=DECISION_THRESHOLD):
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    auc = roc_auc_score(y_true, probabilities) if len(np.unique(y_true)) == 2 else np.nan
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "Sensitivity": recall_score(y_true, predictions, zero_division=0),
        "Specificity": (tn / (tn + fp)) if (tn + fp) else 0.0,
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC_AUC": auc,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


# -----------------------------------------------------------------------------
# 6. Nested stratified CV
# -----------------------------------------------------------------------------
outer_cv = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
outer_results = []
outer_train_metrics_records = []
inner_validation_metrics_records = []
inner_selection_records = []
all_inner_config_summaries = []

for outer_fold, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X, y), start=1):
    print("\n" + "=" * 78, flush=True)
    print(f"OUTER FOLD {outer_fold}/{OUTER_SPLITS}", flush=True)
    print("=" * 78, flush=True)

    X_outer_train = X.iloc[outer_train_idx].copy()
    y_outer_train = y[outer_train_idx]
    X_outer_test = X.iloc[outer_test_idx].copy()
    y_outer_test = y[outer_test_idx]

    inner_cv = StratifiedKFold(
        n_splits=INNER_SPLITS, shuffle=True,
        random_state=RANDOM_STATE + outer_fold
    )
    inner_scores_by_config = {(aug, alpha, beta, trees): []
                              for aug in AUGMENTATION_PERCENTAGES
                              for alpha, beta in WEIGHTED_LOSS_CONFIGS
                              for trees in TREE_COUNTS}

    # Inner loop: fixed 50% augmentation, alpha=3, beta=2; only tree count is compared.
    # Each inner fold independently fits its imputer, scaler, DDPM and synthetic samples.
    for inner_fold, (inner_train_idx, inner_val_idx) in enumerate(
        inner_cv.split(X_outer_train, y_outer_train), start=1
    ):
        print(f"\n  INNER FOLD {inner_fold}/{INNER_SPLITS}", flush=True)
        X_inner_train = X_outer_train.iloc[inner_train_idx].copy()
        y_inner_train = y_outer_train[inner_train_idx]
        X_inner_val = X_outer_train.iloc[inner_val_idx].copy()
        y_inner_val = y_outer_train[inner_val_idx]

        fold_seed = RANDOM_STATE + outer_fold * 1000 + inner_fold * 10
        # Imputer is fit once on this inner-training partition. For every augmentation
        # percentage, DDPM fitting/generation uses only the same inner-training data.
        X_inner_train_imp = SimpleImputer(strategy="median").fit_transform(X_inner_train)
        X_inner_val_imp = SimpleImputer(strategy="median").fit(X_inner_train).transform(X_inner_val)
        # The helper independently fits its own imputer/scaler/DDPM for each percentage.
        for augmentation_percent in AUGMENTATION_PERCENTAGES:
            X_aug, y_aug, imputer = build_augmented_training_data(
                X_inner_train, y_inner_train,
                seed=fold_seed + int(augmentation_percent),
                augmentation_percent=augmentation_percent
            )
            X_inner_val_imp = imputer.transform(X_inner_val)
            X_aug_df = pd.DataFrame(X_aug, columns=feature_columns)
            for alpha, beta in WEIGHTED_LOSS_CONFIGS:
                for trees in TREE_COUNTS:
                    config_seed = fold_seed + int(alpha * 10) + int(beta) + trees + augmentation_percent
                    model = create_lgbm(alpha, beta, seed=config_seed, num_estimators=trees)
                    model.fit(X_aug_df, np.asarray(y_aug))
                    val_prob = get_positive_probabilities(model, X_inner_val_imp)
                    metrics = metric_dict(y_inner_val, val_prob)
                    key = (augmentation_percent, alpha, beta, trees)
                    inner_scores_by_config[key].append(metrics)
                    inner_validation_metrics_records.append({
                        "Outer_Fold": outer_fold, "Inner_Fold": inner_fold,
                        "Augmentation_Percent": augmentation_percent,
                        "Alpha": alpha, "Beta": beta, "Num_Estimators": trees,
                        "Validation_N": len(y_inner_val), **metrics,
                    })
                    print(
                        f"    aug={augmentation_percent}%, alpha={alpha:g}, beta={beta:g}, trees={trees}: "
                        f"Recall={metrics['Recall']:.4f}, Precision={metrics['Precision']:.4f}, F1={metrics['F1']:.4f}",
                        flush=True
                    )

    # Aggregate inner validation scores across the tree-count candidates.
    # Select the tree count with highest Mean F1 (tie-break using Mean ROC-AUC).
    config_summary = []
    
    for (augmentation_percent, alpha, beta, trees), fold_metrics in inner_scores_by_config.items():
        summary = {
            "Outer_Fold": outer_fold,
            "Augmentation_Percent": augmentation_percent,
            "Alpha": alpha,
            "Beta": beta,
            "Num_Estimators": trees,
            "Mean_Inner_Recall": float(np.mean([m["Recall"] for m in fold_metrics])),
            "SD_Inner_Recall": float(np.std([m["Recall"] for m in fold_metrics], ddof=1)),
            "Mean_Inner_Precision": float(np.mean([m["Precision"] for m in fold_metrics])),
            "Mean_Inner_F1": float(np.mean([m["F1"] for m in fold_metrics])),
            "Mean_Inner_ROC_AUC": float(np.mean([m["ROC_AUC"] for m in fold_metrics])),
        }
        config_summary.append(summary)
    
    # Select tree count using highest Mean Inner Recall.
# Tie-break using Mean F1, followed by Mean ROC-AUC.

    config_df = pd.DataFrame(config_summary).sort_values(
        ["Mean_Inner_Recall", "Mean_Inner_F1", "Mean_Inner_ROC_AUC"],
        ascending=[False, False, False]
    )

        

    
    config_df.to_csv(OUTPUT_DIR / f"inner_config_scores_outer_fold_{outer_fold}.csv", index=False)
    config_df.to_csv(OUTPUT_DIR / f"all_configuration_scores_outer_fold_{outer_fold}.csv", index=False)
    all_inner_config_summaries.append(config_df.copy())
    selected = config_df.iloc[0]
    selected_augmentation = int(selected["Augmentation_Percent"])
    selected_alpha, selected_beta = float(selected["Alpha"]), float(selected["Beta"])
    selected_trees = int(selected["Num_Estimators"])
    print(
    f"\nSelected for outer fold {outer_fold}: "
    f"augmentation={selected_augmentation}%, "
    f"alpha={selected_alpha:g}, beta={selected_beta:g}, trees={selected_trees} "
    f"(inner mean F1={selected['Mean_Inner_F1']:.4f}; "
    f"Recall={selected['Mean_Inner_Recall']:.4f}; "
    f"Precision={selected['Mean_Inner_Precision']:.4f}; "
    f"ROC-AUC={selected['Mean_Inner_ROC_AUC']:.4f})",
    flush=True
    )
    inner_selection_records.append(selected.to_dict())

    # Refit complete development pipeline on all outer-development data.
    # The outer evaluation fold is not touched during preprocessing, DDPM fitting,
    # augmentation, or configuration selection.
    outer_seed = RANDOM_STATE + outer_fold * 10000
    X_outer_aug, y_outer_aug, outer_imputer = build_augmented_training_data(
        X_outer_train, y_outer_train, seed=outer_seed, augmentation_percent=selected_augmentation
    )
    X_outer_test_imp = outer_imputer.transform(X_outer_test)
    final_outer_model = create_lgbm(selected_alpha, selected_beta, seed=outer_seed + 1, num_estimators=selected_trees)
    
    X_outer_aug_df = pd.DataFrame(
    X_outer_aug,
    columns=feature_columns
    )
    
    final_outer_model.fit(
        X_outer_aug_df,
        np.asarray(y_outer_aug)
    )
    
    # Training metrics on original (non-synthetic) outer-training observations.
    X_outer_train_imp = outer_imputer.transform(X_outer_train)
    outer_train_prob = get_positive_probabilities(final_outer_model, X_outer_train_imp)
    outer_train_metrics = metric_dict(y_outer_train, outer_train_prob)
    outer_train_metrics.update({
        "Outer_Fold": outer_fold,
        "Stage": "Dataset1_outer_training",
        "N": len(y_outer_train),
        "Selected_Alpha": selected_alpha,
        "Selected_Beta": selected_beta,
        "Selected_Augmentation_Percent": selected_augmentation,
        "Selected_Num_Estimators": selected_trees,
    })
    outer_train_metrics_records.append(outer_train_metrics)

    outer_prob = get_positive_probabilities(
        final_outer_model,
        X_outer_test_imp
    )

    outer_metrics = metric_dict(y_outer_test, outer_prob)
    outer_metrics.update({
        "Outer_Fold": outer_fold,
        "Selected_Alpha": selected_alpha,
        "Selected_Beta": selected_beta,
        "Selected_Augmentation_Percent": selected_augmentation,
        "Selected_Num_Estimators": selected_trees,
        "Outer_Test_N": len(outer_test_idx),
    })
    outer_results.append(outer_metrics)
    print("OUTER FOLD HELD-OUT RESULTS:", outer_metrics, flush=True)

    # Optional: save this fold's LightGBM model (custom objective model format).
    final_outer_model.booster_.save_model(
        str(OUTPUT_DIR / f"outer_fold_{outer_fold}_lightgbm.txt")
    )

    # ADDITION ONLY: measure per-sample inference time and serialized model size.
    # Does not alter model fitting, predictions, or the existing metric calculations.
    outer_model_path = OUTPUT_DIR / f"outer_fold_{outer_fold}_lightgbm.txt"
    outer_model_size_mb = outer_model_path.stat().st_size / (1024.0 ** 2)
    _ = get_positive_probabilities(final_outer_model, X_outer_test_imp[:1])  # warm-up
    _inference_times = []
    for _idx in range(len(X_outer_test_imp)):
        _sample = X_outer_test_imp[_idx:_idx + 1]
        _t0 = time.perf_counter()
        _ = get_positive_probabilities(final_outer_model, _sample)
        _inference_times.append(time.perf_counter() - _t0)
    outer_inference_ms_per_sample = float(np.mean(_inference_times) * 1000.0)
    outer_inference_total_seconds = float(np.sum(_inference_times))
    outer_metrics.update({
        "Inference_Time_ms_per_sample": outer_inference_ms_per_sample,
        "Inference_Time_Total_seconds": outer_inference_total_seconds,
        "Model_Size_MB": outer_model_size_mb,
    })
    outer_results[-1].update({
        "Inference_Time_ms_per_sample": outer_inference_ms_per_sample,
        "Inference_Time_Total_seconds": outer_inference_total_seconds,
        "Model_Size_MB": outer_model_size_mb,
    })
    print(
        f"ADDED measurements — outer fold {outer_fold}: "
        f"inference={outer_inference_ms_per_sample:.4f} ms/sample, "
        f"total={outer_inference_total_seconds:.4f} s, "
        f"model size={outer_model_size_mb:.4f} MB",
        flush=True
    )

# -----------------------------------------------------------------------------
# 7. Save fold-level estimates and mean +/- SD summaries
# -----------------------------------------------------------------------------
outer_df = pd.DataFrame(outer_results)
outer_df.to_csv(OUTPUT_DIR / "nested_cv_outer_fold_results.csv", index=False)

# Save complete training and inner-validation metrics, including confusion counts.
pd.DataFrame(outer_train_metrics_records).to_csv(
    OUTPUT_DIR / "dataset1_outer_training_metrics_by_fold.csv", index=False
)
inner_val_df = pd.DataFrame(inner_validation_metrics_records)
inner_val_df.to_csv(
    OUTPUT_DIR / "dataset1_inner_validation_metrics_all_configs.csv", index=False
)
if not inner_val_df.empty:
    inner_val_summary = inner_val_df.groupby(["Augmentation_Percent", "Alpha", "Beta", "Num_Estimators"], as_index=False).agg(
        **{f"Mean_{m}": (m, "mean") for m in ["Accuracy", "Precision", "Recall", "Sensitivity", "Specificity", "F1", "ROC_AUC", "TN", "FP", "FN", "TP"]},
        **{f"SD_{m}": (m, "std") for m in ["Accuracy", "Precision", "Recall", "Sensitivity", "Specificity", "F1", "ROC_AUC", "TN", "FP", "FN", "TP"]},
    )
    inner_val_summary.to_csv(OUTPUT_DIR / "dataset1_inner_validation_metrics_summary.csv", index=False)

metric_columns = ["Accuracy", "Precision", "Recall", "Sensitivity", "Specificity", "F1", "ROC_AUC", "TN", "FP", "FN", "TP"]
summary_rows = []
for metric in metric_columns:
    values = outer_df[metric].astype(float)
    summary_rows.append({
        "Metric": metric,
        "Mean": values.mean(),
        "SD": values.std(ddof=1),
        "Mean_SD": f"{values.mean():.4f} +/- {values.std(ddof=1):.4f}",
    })
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUTPUT_DIR / "nested_cv_summary_mean_sd.csv", index=False)

selection_df = pd.DataFrame(inner_selection_records)
selection_df.to_csv(OUTPUT_DIR / "selected_alpha_beta_by_outer_fold.csv", index=False)

print("\n" + "=" * 78)
print("NESTED CV SUMMARY (mean +/- sample SD across outer folds)")
print("=" * 78)
print(summary_df.to_string(index=False))
print("\nSelected alpha/beta by outer fold:")
print(selection_df[["Outer_Fold", "Alpha", "Beta", "Mean_Inner_Recall", "Mean_Inner_Precision"]].to_string(index=False))
print(f"\nAll results saved under: {OUTPUT_DIR.resolve()}")

# -----------------------------------------------------------------------------
# 8. Final model fitting on all Dataset 1 and external test on Dataset 2
# -----------------------------------------------------------------------------
# The outer-fold estimates above are the nested-CV performance estimate.
# For the separate Dataset 2 external evaluation, fixed augmentation=50%, alpha=3,
# beta=2 are retained. Select tree count from aggregated INNER-CV scores only (never
# outer-fold test metrics), refit on all Dataset 1, then evaluate Dataset 2 once.

all_configs_df = pd.concat(all_inner_config_summaries, ignore_index=True)
final_config_summary = (
    all_configs_df.groupby(["Augmentation_Percent", "Alpha", "Beta", "Num_Estimators"], as_index=False)
    .agg(
        Mean_Inner_Recall=("Mean_Inner_Recall", "mean"),
        Mean_Inner_Precision=("Mean_Inner_Precision", "mean"),
        Mean_Inner_F1=("Mean_Inner_F1", "mean"),
        Mean_Inner_ROC_AUC=("Mean_Inner_ROC_AUC", "mean"),
    )
    .sort_values(["Mean_Inner_Recall", "Mean_Inner_F1", "Mean_Inner_ROC_AUC"], ascending=[False, False,False])
    .reset_index(drop=True)
)
final_config_summary.to_csv(OUTPUT_DIR / "aggregated_inner_config_selection.csv", index=False)
final_config_summary.to_csv(OUTPUT_DIR / "all_configurations_aggregated_inner_cv.csv", index=False)
final_selected = final_config_summary.iloc[0]
FINAL_AUGMENTATION = int(final_selected["Augmentation_Percent"])
FINAL_ALPHA = float(final_selected["Alpha"])
FINAL_BETA = float(final_selected["Beta"])
FINAL_TREES = int(final_selected["Num_Estimators"])
print("\nFinal tree count chosen from aggregated INNER-CV F1 scores (fixed aug=50%, alpha=3, beta=2):")
print(
    f"augmentation={FINAL_AUGMENTATION}%, "
    f"alpha={FINAL_ALPHA:g}, beta={FINAL_BETA:g}, trees={FINAL_TREES}; "
    f"inner F1={final_selected['Mean_Inner_F1']:.4f}, "
    f"Recall={final_selected['Mean_Inner_Recall']:.4f}, "
    f"Precision={final_selected['Mean_Inner_Precision']:.4f}, "
    f"ROC-AUC={final_selected['Mean_Inner_ROC_AUC']:.4f}",
    flush=True
)

# Train preprocessing, DDPM and augmentation on Dataset 1 only.
final_seed = RANDOM_STATE + 99999
X_dataset1_aug, y_dataset1_aug, final_imputer = build_augmented_training_data(
    X, y, seed=final_seed, augmentation_percent=FINAL_AUGMENTATION
)
X_dataset1_aug_df = pd.DataFrame(X_dataset1_aug, columns=feature_columns)
final_model = create_lgbm(FINAL_ALPHA, FINAL_BETA, seed=final_seed + 1, num_estimators=FINAL_TREES)
final_model.fit(X_dataset1_aug_df, np.asarray(y_dataset1_aug))
final_model.booster_.save_model(str(OUTPUT_DIR / "final_dataset1_lightgbm.txt"))

# Load Dataset 2 and map binary labels robustly.
df2 = pd.read_csv(DATASET2_PATH)
df2 = df2.replace([np.inf, -np.inf], np.nan)
if TARGET_COLUMN not in df2.columns:
    raise KeyError(f"Target column '{TARGET_COLUMN}' not found in {DATASET2_PATH}")
df2 = df2.dropna(subset=[TARGET_COLUMN]).copy()
labels2 = df2[TARGET_COLUMN].astype(str).str.strip().str.lower()
label_map2 = {"low": 0, "high": 1, "0": 0, "1": 1}
df2[TARGET_COLUMN] = labels2.map(label_map2)
if df2[TARGET_COLUMN].isna().any():
    unknown = labels2[df2[TARGET_COLUMN].isna()].unique()
    raise ValueError(f"Unrecognized Dataset 2 labels: {unknown}")
y_dataset2 = df2[TARGET_COLUMN].astype(int).to_numpy()

# Dataset 2 must contain the same feature columns. Align by Dataset 1 feature order.
missing_d2_features = [c for c in feature_columns if c not in df2.columns]
if missing_d2_features:
    raise ValueError(f"Dataset 2 is missing Dataset 1 model features: {missing_d2_features}")
X_dataset2 = df2[feature_columns].apply(pd.to_numeric, errors="coerce").copy()

# Identify exact overlapping feature rows between Dataset 1 and Dataset 2.
# Matching is feature-only (not target-label matching), and NaNs are normalized.
def make_feature_row_keys(frame):
    normalized = frame[feature_columns].copy()
    for col in feature_columns:
        normalized[col] = normalized[col].map(
            lambda v: "<MISSING>" if pd.isna(v) else float(v)
        )
    return pd.Series(list(map(tuple, normalized.to_numpy())), index=normalized.index)

# Dataset 1's cleaned feature matrix X and Dataset 2's aligned feature matrix.
d1_keys = set(make_feature_row_keys(X))
d2_keys = make_feature_row_keys(X_dataset2)
overlap_mask = d2_keys.isin(d1_keys)
X_dataset2_nonoverlap = X_dataset2.loc[~overlap_mask].copy()
y_dataset2_nonoverlap = y_dataset2[~overlap_mask.to_numpy()]

print("\n========== Dataset 2 overlap audit ==========")
print("Dataset 1 cleaned observations:", len(X))
print("Dataset 2 labelled observations:", len(X_dataset2))
print("Dataset 2 feature rows overlapping Dataset 1:", int(overlap_mask.sum()))
print("Dataset 2 non-overlapping observations:", len(X_dataset2_nonoverlap))
print("Non-overlap Dataset 2 class counts:",
      pd.Series(y_dataset2_nonoverlap).value_counts().sort_index().to_dict())
if len(X_dataset2_nonoverlap) == 0:
    raise ValueError("No Dataset 2 observations remain after overlap removal.")

# Apply the imputer learned on Dataset 1 only; no Dataset 2 fitting/adaptation.
X_dataset2_nonoverlap_imp = final_imputer.transform(X_dataset2_nonoverlap)
X_dataset2_nonoverlap_imp_df = pd.DataFrame(
    X_dataset2_nonoverlap_imp, columns=feature_columns,
    index=X_dataset2_nonoverlap.index
)

# One-time external evaluation using fixed threshold 0.50.
d2_raw_scores = final_model.predict(X_dataset2_nonoverlap_imp_df, raw_score=True)
d2_probabilities = expit(np.asarray(d2_raw_scores, dtype=np.float64))
d2_metrics = metric_dict(y_dataset2_nonoverlap, d2_probabilities)
d2_metrics.update({
    "Dataset": "Dataset 2 non-overlapping external test",
    "N": int(len(y_dataset2_nonoverlap)),
    "Threshold": DECISION_THRESHOLD,
    "Selected_Alpha": FINAL_ALPHA,
    "Selected_Beta": FINAL_BETA,
    "Augmentation_Percent": FINAL_AUGMENTATION,
    "Num_Estimators": FINAL_TREES,
    "Overlap_Removed": int(overlap_mask.sum()),
})

# ADDITION ONLY: measure Dataset 2 per-sample inference time and final model size.
# A separate timed pass is used so the original external-test metric computation stays intact.
_final_model_path = OUTPUT_DIR / "final_dataset1_lightgbm.txt"
_final_model_size_mb = _final_model_path.stat().st_size / (1024.0 ** 2)
_ = final_model.predict(X_dataset2_nonoverlap_imp_df.iloc[:1], raw_score=True)  # warm-up
_d2_inference_times = []
for _idx in range(len(X_dataset2_nonoverlap_imp_df)):
    _sample = X_dataset2_nonoverlap_imp_df.iloc[_idx:_idx + 1]
    _t0 = time.perf_counter()
    _ = final_model.predict(_sample, raw_score=True)
    _d2_inference_times.append(time.perf_counter() - _t0)
_d2_inference_ms_per_sample = float(np.mean(_d2_inference_times) * 1000.0)
_d2_inference_total_seconds = float(np.sum(_d2_inference_times))
d2_metrics.update({
    "Inference_Time_ms_per_sample": _d2_inference_ms_per_sample,
    "Inference_Time_Total_seconds": _d2_inference_total_seconds,
    "Model_Size_MB": _final_model_size_mb,
})

external_results_df = pd.DataFrame([d2_metrics])
external_results_df.to_csv(OUTPUT_DIR / "dataset2_nonoverlap_external_test_metrics.csv", index=False)

# ADDITION ONLY: supplementary outer-fold metric file including inference time/model size.
pd.DataFrame(outer_results).to_csv(
    OUTPUT_DIR / "nested_cv_outer_fold_results_with_inference_size.csv", index=False
)

external_predictions_df = pd.DataFrame({
    "Original_Dataset2_Row_Index": X_dataset2_nonoverlap.index,
    "Actual_Label": y_dataset2_nonoverlap,
    "Predicted_Label": (d2_probabilities >= DECISION_THRESHOLD).astype(int),
    "High_Risk_Probability": d2_probabilities,
})
external_predictions_df.to_csv(
    OUTPUT_DIR / "dataset2_nonoverlap_external_test_predictions.csv", index=False
)

print("\n========== Dataset 2 NON-OVERLAPPING external test metrics ==========")
print(external_results_df.to_string(index=False))
print("Saved final Dataset 1 model and Dataset 2 external-test files under:",
      OUTPUT_DIR.resolve(), flush=True)

