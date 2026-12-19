"""
Repeated-run LightGBM ablation with 50% class-conditional DDPM
and stratified-bootstrap 95% confidence intervals.

The proposed full model (50% DDPM + weighted BCE, alpha=3, beta=2)
is repeated five times. The three ablation configurations are each run once:
1. Original training data + standard binary log-loss.
2. Original training data + weighted BCE (alpha=3, beta=2).
3. 50% DDPM-augmented training data + standard binary log-loss.

Total: five full-model runs plus three single-run ablations (eight model fits).

The Dataset 1 cleaning, fixed stratified 70:20:10 split, training-only
median imputation, DDPM architecture and hyperparameters, LightGBM
hyperparameters, and 0.50 decision threshold follow the supplied code.

The five full-model runs use seeds 42-46 and the same fixed
train/validation/test partition. Each ablation is run once using seed 42.
Train, validation, and test metrics and split-specific stratified-bootstrap
95% CIs are reported for every model fit (10,000 resamples per split).

All experiment results are consolidated into one Excel workbook in ./LightGBM_50pct_DDPM_Ablation/.
"""

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, log_loss
)
from lightgbm import LGBMClassifier
from scipy.special import expit
from scipy.stats import t as student_t


# ============================================================
# 1. Configuration
# ============================================================

DATA_PATH = "Dataset_1_processed.csv"
TARGET_COLUMN = "RiskLevel"

RANDOM_STATE = 42
N_FULL_MODEL_RUNS = 5
BOOTSTRAP_ITERATIONS = 10000
DECISION_THRESHOLD = 0.50

# DDPM settings from the supplied experiment code
AUGMENTATION_PERCENTAGE = 50
DIFFUSION_TIMESTEPS = 700
DIFFUSION_EPOCHS = 1000
DIFFUSION_BATCH_SIZE = 64
DIFFUSION_LEARNING_RATE = 1e-3
DIFFUSION_HIDDEN_DIM = 128

# LightGBM settings from the supplied experiment code
LGBM_N_ESTIMATORS = 200
LGBM_LEARNING_RATE = 0.05

# Custom weighted BCE: alpha weights high-risk (1), beta weights low-risk (0)
CUSTOM_ALPHA = 3.0
CUSTOM_BETA = 2.0

N_INFERENCE_REPEATS = 1000

OUTPUT_DIR = Path("LightGBM_50pct_DDPM_Ablation")
MODEL_DIR = OUTPUT_DIR / "ablation_models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. Load and clean Dataset 1 (same processing policy)
# ============================================================

df = pd.read_csv(DATA_PATH)
print("Original dataset shape:", df.shape)

df = df.replace([np.inf, -np.inf], np.nan)

if TARGET_COLUMN not in df.columns:
    raise ValueError(f"Target column '{TARGET_COLUMN}' was not found.")

print("Rows with missing labels:", int(df[TARGET_COLUMN].isna().sum()))
df = df.dropna(subset=[TARGET_COLUMN]).copy()

df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"Low": 0, "High": 1})
invalid_labels = int(df[TARGET_COLUMN].isna().sum())
if invalid_labels:
    print("Rows with unrecognized/non-binary labels:", invalid_labels)
    df = df.dropna(subset=[TARGET_COLUMN]).copy()

df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

feature_columns = [c for c in df.columns if c != TARGET_COLUMN]
df[feature_columns] = df[feature_columns].apply(
    pd.to_numeric, errors="coerce"
)

duplicate_count = int(
    df.duplicated(subset=feature_columns, keep="first").sum()
)
print("Duplicate feature rows removed:", duplicate_count)
df = df.drop_duplicates(
    subset=feature_columns, keep="first"
).reset_index(drop=True)

X = df[feature_columns].copy()
y = df[TARGET_COLUMN].astype(int).copy()

print("Cleaned dataset shape:", df.shape)
print("Class counts (0=Low, 1=High):")
print(y.value_counts().sort_index())


# ============================================================
# 3. Fixed stratified 70:20:10 split
# ============================================================

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.10, stratify=y, random_state=RANDOM_STATE
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=(2 / 9),
    stratify=y_trainval, random_state=RANDOM_STATE
)

print("\nFixed split sizes:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

# Fit imputer only on original training data.
imputer = SimpleImputer(strategy="median")
X_train_imp = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=feature_columns, index=X_train.index
)
X_val_imp = pd.DataFrame(
    imputer.transform(X_val),
    columns=feature_columns, index=X_val.index
)
X_test_imp = pd.DataFrame(
    imputer.transform(X_test),
    columns=feature_columns, index=X_test.index
)

y_train_np = y_train.to_numpy(dtype=int)
y_val_np = y_val.to_numpy(dtype=int)
y_test_np = y_test.to_numpy(dtype=int)


# ============================================================
# 4. Class-conditional tabular DDPM (same architecture)
# ============================================================

class TabularDenoisingNetwork(nn.Module):
    def __init__(self, feature_dim, hidden_dim, num_timesteps):
        super().__init__()
        self.time_embedding = nn.Embedding(num_timesteps, hidden_dim)
        self.class_embedding = nn.Embedding(2, hidden_dim)
        self.network = nn.Sequential(
            nn.Linear(feature_dim + hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, x_t, timesteps, labels):
        t_embedding = self.time_embedding(timesteps)
        y_embedding = self.class_embedding(labels)
        combined = torch.cat([x_t, t_embedding, y_embedding], dim=1)
        return self.network(combined)


class TabularDDPM:
    def __init__(self, feature_dim, device=DEVICE):
        self.feature_dim = feature_dim
        self.num_timesteps = DIFFUSION_TIMESTEPS
        self.device = device
        self.model = TabularDenoisingNetwork(
            feature_dim, DIFFUSION_HIDDEN_DIM, DIFFUSION_TIMESTEPS
        ).to(device)

        self.betas = torch.linspace(
            1e-4, 0.02, DIFFUSION_TIMESTEPS, device=device
        )
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def fit(self, X_scaled, labels_np):
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(labels_np, dtype=torch.long)
        loader = DataLoader(
            TensorDataset(X_tensor, y_tensor),
            batch_size=DIFFUSION_BATCH_SIZE,
            shuffle=True,
            drop_last=False,
        )
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=DIFFUSION_LEARNING_RATE
        )

        self.model.train()
        for epoch in range(DIFFUSION_EPOCHS):
            epoch_loss = 0.0
            for x_0, labels in loader:
                x_0 = x_0.to(self.device)
                labels = labels.to(self.device)
                batch_size = x_0.shape[0]

                timesteps = torch.randint(
                    0, self.num_timesteps, (batch_size,),
                    device=self.device
                )
                noise = torch.randn_like(x_0)
                alpha_bar_t = self.alpha_bars[timesteps].unsqueeze(1)
                x_t = (
                    torch.sqrt(alpha_bar_t) * x_0
                    + torch.sqrt(1.0 - alpha_bar_t) * noise
                )

                predicted_noise = self.model(x_t, timesteps, labels)
                loss = F.mse_loss(predicted_noise, noise)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            if (epoch + 1) % 100 == 0:
                print(
                    f"  DDPM epoch {epoch + 1}/{DIFFUSION_EPOCHS}, "
                    f"loss={epoch_loss / len(loader):.6f}"
                )

    @torch.no_grad()
    def sample(self, number_of_samples, class_label):
        self.model.eval()
        x = torch.randn(
            number_of_samples, self.feature_dim, device=self.device
        )
        labels = torch.full(
            (number_of_samples,), int(class_label),
            dtype=torch.long, device=self.device
        )

        for timestep in reversed(range(self.num_timesteps)):
            t = torch.full(
                (number_of_samples,), timestep,
                dtype=torch.long, device=self.device
            )
            predicted_noise = self.model(x, t, labels)
            alpha_t = self.alphas[timestep]
            alpha_bar_t = self.alpha_bars[timestep]
            beta_t = self.betas[timestep]

            x = (1.0 / torch.sqrt(alpha_t)) * (
                x - (beta_t / torch.sqrt(1.0 - alpha_bar_t))
                * predicted_noise
            )
            if timestep > 0:
                x = x + torch.sqrt(beta_t) * torch.randn_like(x)

        return x.cpu().numpy()


def generate_50_percent_training_data(seed):
    """Train DDPM on training data only; generate 50% samples per class."""
    set_seed(seed)
    diffusion_scaler = StandardScaler()
    X_train_scaled = diffusion_scaler.fit_transform(X_train_imp)

    diffusion_model = TabularDDPM(
        feature_dim=X_train_scaled.shape[1], device=DEVICE
    )
    print("Training one class-conditional DDPM using both classes...")
    diffusion_model.fit(X_train_scaled, y_train_np)

    synthetic_X, synthetic_y = [], []
    for class_label in (0, 1):
        class_count = int(np.sum(y_train_np == class_label))
        n_synthetic = int(round(
            class_count * AUGMENTATION_PERCENTAGE / 100.0
        ))
        print(
            f"Generating {n_synthetic} synthetic samples for "
            f"class {class_label} from {class_count} original samples"
        )

        generated_scaled = diffusion_model.sample(
            n_synthetic, class_label
        )
        generated_original = diffusion_scaler.inverse_transform(
            generated_scaled
        )
        synthetic_X.append(generated_original)
        synthetic_y.append(
            np.full(n_synthetic, class_label, dtype=int)
        )

    X_augmented = pd.DataFrame(
        np.vstack([X_train_imp.to_numpy(), np.vstack(synthetic_X)]),
        columns=feature_columns
    )
    y_augmented = np.concatenate([y_train_np, np.concatenate(synthetic_y)])
    return X_augmented, y_augmented


# ============================================================
# 5. LightGBM objectives and evaluation helpers
# ============================================================

def make_weighted_bce_objective(alpha, beta):
    def objective(y_true, raw_scores):
        y_true = np.asarray(y_true, dtype=np.float64)
        raw_scores = np.asarray(raw_scores, dtype=np.float64)
        probabilities = expit(raw_scores)
        weights = np.where(y_true == 1, alpha, beta)
        gradients = weights * (probabilities - y_true)
        hessians = weights * probabilities * (1.0 - probabilities)
        return gradients, np.maximum(hessians, 1e-6)
    return objective


def create_lgbm(custom_loss, seed):
    objective = (
        make_weighted_bce_objective(CUSTOM_ALPHA, CUSTOM_BETA)
        if custom_loss else "binary"
    )
    return LGBMClassifier(
        objective=objective,
        n_estimators=LGBM_N_ESTIMATORS,
        learning_rate=LGBM_LEARNING_RATE,
        random_state=seed,
        verbosity=-1,
        n_jobs=-1,
    )


def get_probabilities(model, X_data):
    objective = model.get_params().get("objective", "binary")
    if callable(objective):
        raw = model.predict(X_data, raw_score=True)
        return expit(np.asarray(raw, dtype=np.float64))
    return np.asarray(model.predict_proba(X_data))[:, 1]


def calculate_metrics(y_true, probabilities):
    y_pred = (probabilities >= DECISION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Macro Precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Macro Recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Macro F1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "ROC-AUC": roc_auc_score(y_true, probabilities),
        "Log Loss": log_loss(
            y_true, np.clip(probabilities, 1e-7, 1 - 1e-7),
            labels=[0, 1]
        ),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def stratified_bootstrap_ci(y_true, probabilities, n_bootstrap, seed):
    """Percentile CI with class-stratified test-set resampling."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    low_idx = np.where(y_true == 0)[0]
    high_idx = np.where(y_true == 1)[0]

    metric_names = [
        "Accuracy", "Precision", "Recall", "F1", "Specificity",
        "Macro Precision", "Macro Recall", "Macro F1"
    ]
    boot_values = {name: [] for name in metric_names}

    for _ in range(n_bootstrap):
        sampled = np.concatenate([
            rng.choice(low_idx, len(low_idx), replace=True),
            rng.choice(high_idx, len(high_idx), replace=True)
        ])
        metrics = calculate_metrics(
            y_true[sampled], probabilities[sampled]
        )
        for name in metric_names:
            boot_values[name].append(metrics[name])

    result = {}
    for name, values in boot_values.items():
        result[name + " CI Lower"] = float(np.percentile(values, 2.5))
        result[name + " CI Upper"] = float(np.percentile(values, 97.5))
    return result


def inference_time_ms_per_sample(model, X_data, repeats):
    for _ in range(10):
        get_probabilities(model, X_data)
    start = time.perf_counter()
    for _ in range(repeats):
        get_probabilities(model, X_data)
    elapsed = time.perf_counter() - start
    return elapsed * 1000.0 / (repeats * len(X_data))


# ============================================================
# ============================================================
# 6. Full model plus the three one-off ablation configurations
# ============================================================

FULL_MODEL = {
    "name": "Proposed: 50% DDPM + weighted loss (alpha=3, beta=2)",
    "use_diffusion": True,
    "custom_loss": True,
}

ABLATIONS = [
    {
        "name": "Ablation 1: No diffusion + standard loss",
        "use_diffusion": False,
        "custom_loss": False,
    },
    {
        "name": "Ablation 2: No diffusion + weighted loss (alpha=3, beta=2)",
        "use_diffusion": False,
        "custom_loss": True,
    },
    {
        "name": "Ablation 3: 50% DDPM + standard loss",
        "use_diffusion": True,
        "custom_loss": False,
    },
]


# ============================================================
# 7. Five proposed-model runs, followed by three single-run ablations
# ============================================================

run_rows = []
ci_rows = []
prediction_rows = []


def run_one_configuration(exp, seed, run_number, run_group):
    """Fit one LightGBM configuration and record metrics and CIs."""
    name = exp["name"]
    print("\\nFitting:", name, "| seed:", seed)

    if exp["use_diffusion"]:
        X_fit, y_fit = generate_50_percent_training_data(seed)
    else:
        X_fit, y_fit = X_train_imp, y_train_np

    set_seed(seed)
    model = create_lgbm(exp["custom_loss"], seed)
    model.fit(X_fit, y_fit)

    train_prob = get_probabilities(model, X_fit)
    val_prob = get_probabilities(model, X_val_imp)
    test_prob = get_probabilities(model, X_test_imp)

    train_metrics = calculate_metrics(y_fit, train_prob)
    val_metrics = calculate_metrics(y_val_np, val_prob)
    test_metrics = calculate_metrics(y_test_np, test_prob)

    train_ci = stratified_bootstrap_ci(
        y_fit, train_prob, BOOTSTRAP_ITERATIONS, seed + 10000
    )
    val_ci = stratified_bootstrap_ci(
        y_val_np, val_prob, BOOTSTRAP_ITERATIONS, seed + 20000
    )
    test_ci = stratified_bootstrap_ci(
        y_test_np, test_prob, BOOTSTRAP_ITERATIONS, seed + 30000
    )

    inference_ms = inference_time_ms_per_sample(
        model, X_test_imp, N_INFERENCE_REPEATS
    )

    model_tag = (
        name.lower().replace(" ", "_").replace("+", "plus")
        .replace("(", "").replace(")", "").replace(",", "")
        .replace("=", "").replace(":", "")
    )
    model_path = MODEL_DIR / f"{run_group}_{run_number:02d}_{model_tag}.txt"
    model.booster_.save_model(str(model_path))
    model_size_kb = model_path.stat().st_size / 1024.0

    run_rows.append({
        "Run Group": run_group,
        "Run": run_number,
        "Seed": seed,
        "Configuration": name,
        "Diffusion (%)": 50 if exp["use_diffusion"] else 0,
        "Custom Loss": (
            f"Weighted BCE alpha={CUSTOM_ALPHA}, beta={CUSTOM_BETA}"
            if exp["custom_loss"] else "Standard binary log-loss"
        ),
        **{f"Train {k}": v for k, v in train_metrics.items()},
        **{f"Validation {k}": v for k, v in val_metrics.items()},
        **{f"Test {k}": v for k, v in test_metrics.items()},
        "Inference Time (ms/sample)": inference_ms,
        "Model Size (KB)": model_size_kb,
        "Model File": str(model_path),
    })

    for split_name, split_ci in [
        ("Train", train_ci), ("Validation", val_ci), ("Test", test_ci)
    ]:
        ci_rows.append({
            "Run Group": run_group,
            "Run": run_number,
            "Seed": seed,
            "Configuration": name,
            "Split": split_name,
            **split_ci,
        })

    split_records = [
        ("Train", np.asarray(y_fit), train_prob,
         list(X_fit.index) if hasattr(X_fit, "index") else list(range(len(y_fit)))),
        ("Validation", y_val_np, val_prob, list(X_val.index)),
        ("Test", y_test_np, test_prob, list(X_test.index)),
    ]
    for split_name, y_split, prob_split, indices in split_records:
        for row_index, (actual, prob) in enumerate(zip(y_split, prob_split)):
            prediction_rows.append({
                "Run Group": run_group,
                "Run": run_number,
                "Seed": seed,
                "Configuration": name,
                "Split": split_name,
                "Original_or_Row_Index": int(indices[row_index]),
                "Actual_Label": int(actual),
                "Predicted_Probability": float(prob),
                "Predicted_Label": int(prob >= DECISION_THRESHOLD),
            })

    print(
        f"Train accuracy={train_metrics['Accuracy']:.4f}, "
        f"F1={train_metrics['F1']:.4f}; "
        f"Validation accuracy={val_metrics['Accuracy']:.4f}, "
        f"F1={val_metrics['F1']:.4f}; "
        f"Test accuracy={test_metrics['Accuracy']:.4f}, "
        f"F1={test_metrics['F1']:.4f}, "
        f"ROC-AUC={test_metrics['ROC-AUC']:.4f}"
    )
    print(
        "Test accuracy 95% bootstrap CI: "
        f"{test_ci['Accuracy CI Lower']:.4f} to "
        f"{test_ci['Accuracy CI Upper']:.4f}"
    )


# Full proposed model: five independent runs (seeds 42-46).
for run_idx in range(N_FULL_MODEL_RUNS):
    seed = RANDOM_STATE + run_idx
    print("\\n" + "=" * 85)
    print(f"PROPOSED MODEL RUN {run_idx + 1}/{N_FULL_MODEL_RUNS} | seed={seed}")
    print("=" * 85)
    run_one_configuration(
        FULL_MODEL, seed, run_idx + 1, "Full_Model_Repeated"
    )

# Ablations: one model fit per configuration, using seed 42.
for ablation_idx, exp in enumerate(ABLATIONS, start=1):
    print("\\n" + "=" * 85)
    print(f"ABLATION {ablation_idx}/3 | single run | seed={RANDOM_STATE}")
    print("=" * 85)
    run_one_configuration(
        exp, RANDOM_STATE, 1, f"Ablation_{ablation_idx}_Single"
    )


# 8. Save ALL results in one Excel workbook
# ============================================================

run_df = pd.DataFrame(run_rows)
ci_df = pd.DataFrame(ci_rows)
pred_df = pd.DataFrame(prediction_rows)

numeric_cols = [
    c for c in run_df.select_dtypes(include=[np.number]).columns
    if c not in ["Run", "Seed"]
]
summary = run_df.groupby(["Run Group", "Configuration"])[numeric_cols].agg(
    ["mean", "std", "count"]
)
summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
summary = summary.reset_index()

# Across-run confidence intervals for the mean of the repeated full-model
# metrics. With only one run, an across-run CI is not estimable; those cells
# remain blank for the three single-run ablations.
metric_columns = [
    c for c in run_df.select_dtypes(include=[np.number]).columns
    if c not in ["Run", "Seed", "Diffusion (%)"]
]
across_run_ci_rows = []
for (run_group, configuration), group in run_df.groupby(
    ["Run Group", "Configuration"]
):
    for metric in metric_columns:
        values = group[metric].dropna().to_numpy(dtype=float)
        n = len(values)
        mean_value = float(np.mean(values)) if n else np.nan
        sd_value = float(np.std(values, ddof=1)) if n > 1 else np.nan
        if n > 1:
            standard_error = sd_value / np.sqrt(n)
            critical_value = float(student_t.ppf(0.975, df=n - 1))
            ci_lower = mean_value - critical_value * standard_error
            ci_upper = mean_value + critical_value * standard_error
        else:
            ci_lower = np.nan
            ci_upper = np.nan
        across_run_ci_rows.append({
            "Run Group": run_group,
            "Configuration": configuration,
            "Metric": metric,
            "Number of Runs": n,
            "Mean": mean_value,
            "SD": sd_value,
            "Across-Run 95% CI Lower": ci_lower,
            "Across-Run 95% CI Upper": ci_upper,
        })
across_run_ci_df = pd.DataFrame(across_run_ci_rows)

ci_numeric_cols = [
    c for c in ci_df.select_dtypes(include=[np.number]).columns
    if c not in ["Run", "Seed"]
]
ci_summary = (
    ci_df.groupby(["Run Group", "Configuration", "Split"])[ci_numeric_cols]
    .agg(["mean", "std", "count"])
)
ci_summary.columns = [
    f"{metric}_{stat}" if stat else metric
    for metric, stat in ci_summary.columns
]
ci_summary = ci_summary.reset_index()

excel_path = OUTPUT_DIR / "LightGBM_50pct_DDPM_Ablation_Results.xlsx"

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    run_df.to_excel(writer, sheet_name="Per_Run_Results", index=False)
    summary.to_excel(writer, sheet_name="Mean_and_SD", index=False)
    ci_df.to_excel(writer, sheet_name="Bootstrap_CI_Per_Run", index=False)
    ci_summary.to_excel(writer, sheet_name="Bootstrap_CI_Summary", index=False)
    across_run_ci_df.to_excel(writer, sheet_name="Across_Run_95CI", index=False)
    pred_df.to_excel(writer, sheet_name="Test_Predictions", index=False)

    # Add a compact experiment-configuration sheet.
    setup_df = pd.DataFrame([
        ["Dataset", DATA_PATH],
        ["Dataset partition", "Fixed stratified 70:20:10; random_state=42"],
        ["Proposed full-model repeated runs", N_FULL_MODEL_RUNS],
        ["Number of ablation configurations", len(ABLATIONS)],
        ["Ablation repetitions", "One run per ablation configuration"],
        ["Total model fits", N_FULL_MODEL_RUNS + len(ABLATIONS)],
        ["Full-model run seeds", ", ".join(str(RANDOM_STATE + i) for i in range(N_FULL_MODEL_RUNS))],
        ["Ablation seed", RANDOM_STATE],
        ["Decision threshold", DECISION_THRESHOLD],
        ["DDPM augmentation", "50% per class"],
        ["DDPM timesteps", DIFFUSION_TIMESTEPS],
        ["DDPM epochs", DIFFUSION_EPOCHS],
        ["DDPM batch size", DIFFUSION_BATCH_SIZE],
        ["DDPM learning rate", DIFFUSION_LEARNING_RATE],
        ["DDPM hidden dimension", DIFFUSION_HIDDEN_DIM],
        ["LightGBM estimators", LGBM_N_ESTIMATORS],
        ["LightGBM learning rate", LGBM_LEARNING_RATE],
        ["Weighted BCE alpha (high-risk)", CUSTOM_ALPHA],
        ["Weighted BCE beta (low-risk)", CUSTOM_BETA],
        ["Bootstrap iterations per run", BOOTSTRAP_ITERATIONS],
        ["Bootstrap method", "Percentile; stratified by observed test class"],
        ["Configurations",
         "Full model: 50% DDPM + weighted BCE (3,2), five runs; "
         "Ablation 1: no diffusion + standard loss, one run; "
         "Ablation 2: no diffusion + weighted BCE (3,2), one run; "
         "Ablation 3: 50% DDPM + standard loss, one run"],
        ["Repeated-run design",
         "Five full-model runs (seeds 42-46); each ablation run once (seed 42); "
         "fixed 70:20:10 partition"],
        ["Reported split metrics",
         "Train, validation, and test metrics for all eight model fits"],
        ["Confidence intervals",
         "Split-specific stratified percentile-bootstrap 95% CIs; 10,000 resamples per fit"],
        ["CI interpretation",
         "Per-run stratified bootstrap CIs quantify split-level sampling uncertainty. "
         "Across_Run_95CI reports t-based 95% CIs for the mean across five full-model runs; "
         "not estimable for one-run ablations."],
    ], columns=["Setting", "Value"])
    setup_df.to_excel(writer, sheet_name="Experiment_Setup", index=False)

    # Improve readability of every worksheet.
    for worksheet in writer.book.worksheets:
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions
        for column_cells in worksheet.columns:
            max_length = max(
                len(str(cell.value)) if cell.value is not None else 0
                for cell in column_cells
            )
            worksheet.column_dimensions[column_cells[0].column_letter].width = min(
                max(max_length + 2, 12), 42
            )

print("\n" + "=" * 90)
print("REPEATED-RUN ABLATION SUMMARY (mean and standard deviation)")
print("=" * 90)
wanted = [
    "Run Group", "Configuration",
    "Test Accuracy_mean", "Test Accuracy_std",
    "Test Precision_mean", "Test Precision_std",
    "Test Recall_mean", "Test Recall_std",
    "Test F1_mean", "Test F1_std",
    "Test Macro Precision_mean", "Test Macro Precision_std",
    "Test Macro Recall_mean", "Test Macro Recall_std",
    "Test Macro F1_mean", "Test Macro F1_std",
    "Test Log Loss_mean", "Test Log Loss_std",
    "Inference Time (ms/sample)_mean",
    "Model Size (KB)_mean",
]
print(summary[[c for c in wanted if c in summary.columns]].to_string(index=False))

print("\n" + "=" * 90)
print("STRATIFIED-BOOTSTRAP 95% CI SUMMARY (mean and SD of run-specific bounds)")
print("=" * 90)
ci_wanted = [
    "Run Group", "Configuration", "Split",
    "Accuracy CI Lower_mean", "Accuracy CI Upper_mean",
    "Precision CI Lower_mean", "Precision CI Upper_mean",
    "Recall CI Lower_mean", "Recall CI Upper_mean",
    "F1 CI Lower_mean", "F1 CI Upper_mean",
]
print(ci_summary[[c for c in ci_wanted if c in ci_summary.columns]].to_string(index=False))

print("\nAll results saved in one Excel workbook:", excel_path.resolve())

