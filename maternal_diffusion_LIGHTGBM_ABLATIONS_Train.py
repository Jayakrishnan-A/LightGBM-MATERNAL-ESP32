import copy
import pandas as pd
import numpy as np
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from scipy.special import expit

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# =========================================================
# 1. Configuration
# =========================================================

DATA_PATH = "Dataset_1_processed.csv"
RANDOM_STATE = 42

AUGMENTATION_PERCENTAGES = [10, 20, 30, 40, 50]

# Fixed decision threshold for every experiment
DECISION_THRESHOLD = 0.50

# Diffusion configuration
DIFFUSION_TIMESTEPS = 700
DIFFUSION_EPOCHS = 1000
DIFFUSION_BATCH_SIZE = 64
DIFFUSION_LEARNING_RATE = 1e-3
DIFFUSION_HIDDEN_DIM = 128

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

print("Using device:", DEVICE)



# =========================================================
# 2. Load dataset, remove missing labels and duplicate features
# =========================================================

df = pd.read_csv(DATA_PATH)

TARGET_COLUMN = "RiskLevel"

print("Original dataset shape:", df.shape)

# Replace infinite values with NaN
df = df.replace([np.inf, -np.inf], np.nan)

# Remove rows where the target label is missing
missing_label_count = df[TARGET_COLUMN].isna().sum()
print("Rows with missing labels:", missing_label_count)

df = df.dropna(subset=[TARGET_COLUMN]).copy()

# Convert binary risk labels
label_map = {
    "Low": 0,
    "High": 1
}

df[TARGET_COLUMN] = df[TARGET_COLUMN].map(label_map)

# Remove rows with labels other than Low or High
invalid_label_count = df[TARGET_COLUMN].isna().sum()
if invalid_label_count > 0:
    print("Rows with unrecognized labels:", invalid_label_count)
    df = df.dropna(subset=[TARGET_COLUMN]).copy()

df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

# Convert all feature columns to numeric
feature_columns = [
    col for col in df.columns if col != TARGET_COLUMN
]

df[feature_columns] = df[feature_columns].apply(
    pd.to_numeric, errors="coerce"
)

# Remove duplicate feature combinations, ignoring the label.
# Keep the first occurrence.
duplicate_feature_count = df.duplicated(
    subset=feature_columns,
    keep="first"
).sum()

print("Duplicate feature rows:", int(duplicate_feature_count))

df = df.drop_duplicates(
    subset=feature_columns,
    keep="first"
).reset_index(drop=True)

print("Dataset shape after cleaning:", df.shape)
print("Missing feature values before imputation:")
print(df[feature_columns].isna().sum())


# =========================================================
# 3. Separate features and labels
# =========================================================

X = df.drop(columns=[TARGET_COLUMN]).copy()
y = df[TARGET_COLUMN].astype(int)


# =========================================================
# 4. Split data: 70% train, 20% validation, 10% test
# =========================================================

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X,
    y,
    test_size=0.10,
    stratify=y,
    random_state=RANDOM_STATE
)

X_train, X_val, y_train, y_val = train_test_split(
    X_trainval,
    y_trainval,
    test_size=(2 / 9),
    stratify=y_trainval,
    random_state=RANDOM_STATE
)

print("\nSplit sizes:")
print("Train:", len(X_train), f"({len(X_train) / len(df):.1%})")
print("Validation:", len(X_val), f"({len(X_val) / len(df):.1%})")
print("Test:", len(X_test), f"({len(X_test) / len(df):.1%})")


# =========================================================
# 5. Impute missing feature values using training data only
# =========================================================

imputer = SimpleImputer(strategy="median")

X_train_imp = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)

X_val_imp = pd.DataFrame(
    imputer.transform(X_val),
    columns=X_val.columns,
    index=X_val.index
)

X_test_imp = pd.DataFrame(
    imputer.transform(X_test),
    columns=X_test.columns,
    index=X_test.index
)

print("\nMissing values after imputation:")
print("Train:", int(X_train_imp.isna().sum().sum()))
print("Validation:", int(X_val_imp.isna().sum().sum()))
print("Test:", int(X_test_imp.isna().sum().sum()))


# =========================================================
# 6. Define baseline models
# =========================================================

def create_models():
    """Return fresh model instances for each experiment."""

    return {
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
            verbosity=-1
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),

        "AdaBoost": AdaBoostClassifier(
            random_state=RANDOM_STATE
        ),

        "SVM": CalibratedClassifierCV(
            estimator=SVC(),
            cv=5,
            ensemble=False
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5
        ),

        "Naive Bayes": GaussianNB(),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    }


# =========================================================
# 7. Class-conditional tabular DDPM
# =========================================================

class TabularDenoisingNetwork(nn.Module):

    def __init__(self, feature_dim, hidden_dim, num_timesteps):
        super().__init__()

        self.time_embedding = nn.Embedding(
            num_timesteps, hidden_dim
        )

        self.class_embedding = nn.Embedding(2, hidden_dim)

        self.network = nn.Sequential(
            nn.Linear(feature_dim + hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )

    def forward(self, x_t, timesteps, labels):

        t_embedding = self.time_embedding(timesteps)
        y_embedding = self.class_embedding(labels)

        combined = torch.cat(
            [x_t, t_embedding, y_embedding],
            dim=1
        )

        return self.network(combined)


class TabularDDPM:

    def __init__(
        self,
        feature_dim,
        num_timesteps=250,
        hidden_dim=128,
        device=DEVICE
    ):

        self.feature_dim = feature_dim
        self.num_timesteps = num_timesteps
        self.device = device

        self.model = TabularDenoisingNetwork(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            num_timesteps=num_timesteps
        ).to(device)

        self.betas = torch.linspace(
            1e-4, 0.02, num_timesteps, device=device
        )

        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def fit(self, X_train_scaled, y_train):

        X_tensor = torch.tensor(
            X_train_scaled,
            dtype=torch.float32
        )

        y_tensor = torch.tensor(
            np.asarray(y_train),
            dtype=torch.long
        )

        dataset = TensorDataset(X_tensor, y_tensor)

        loader = DataLoader(
            dataset,
            batch_size=DIFFUSION_BATCH_SIZE,
            shuffle=True,
            drop_last=False
        )

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=DIFFUSION_LEARNING_RATE
        )

        self.model.train()

        for epoch in range(DIFFUSION_EPOCHS):

            epoch_loss = 0.0

            for x_0, labels in loader:

                x_0 = x_0.to(self.device)
                labels = labels.to(self.device)

                batch_size = x_0.shape[0]

                timesteps = torch.randint(
                    0,
                    self.num_timesteps,
                    (batch_size,),
                    device=self.device
                )

                noise = torch.randn_like(x_0)

                alpha_bar_t = self.alpha_bars[
                    timesteps
                ].unsqueeze(1)

                x_t = (
                    torch.sqrt(alpha_bar_t) * x_0
                    + torch.sqrt(1.0 - alpha_bar_t) * noise
                )

                predicted_noise = self.model(
                    x_t,
                    timesteps,
                    labels
                )

                loss = F.mse_loss(predicted_noise, noise)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            if (epoch + 1) % 100 == 0:
                print(
                    f"Diffusion epoch {epoch + 1}/{DIFFUSION_EPOCHS}, "
                    f"loss={epoch_loss / len(loader):.6f}"
                )

    @torch.no_grad()
    def sample(self, number_of_samples, class_label):

        self.model.eval()

        x = torch.randn(
            number_of_samples,
            self.feature_dim,
            device=self.device
        )

        labels = torch.full(
            (number_of_samples,),
            int(class_label),
            dtype=torch.long,
            device=self.device
        )

        for timestep in reversed(range(self.num_timesteps)):

            t = torch.full(
                (number_of_samples,),
                timestep,
                dtype=torch.long,
                device=self.device
            )

            predicted_noise = self.model(x, t, labels)

            alpha_t = self.alphas[timestep]
            alpha_bar_t = self.alpha_bars[timestep]
            beta_t = self.betas[timestep]

            x = (1.0 / torch.sqrt(alpha_t)) * (
                x - (
                    beta_t / torch.sqrt(1.0 - alpha_bar_t)
                ) * predicted_noise
            )

            if timestep > 0:
                noise = torch.randn_like(x)
                x = x + torch.sqrt(beta_t) * noise

        return x.cpu().numpy()


# =========================================================
# 8. Scale and train diffusion using training data only
# =========================================================

diffusion_scaler = StandardScaler()

X_train_scaled = diffusion_scaler.fit_transform(X_train_imp)

diffusion_model = TabularDDPM(
    feature_dim=X_train_scaled.shape[1],
    num_timesteps=DIFFUSION_TIMESTEPS,
    hidden_dim=DIFFUSION_HIDDEN_DIM,
    device=DEVICE
)

print("\nTraining class-conditional diffusion model...")

diffusion_model.fit(
    X_train_scaled,
    y_train.to_numpy()
)


# =========================================================
# 9. Generate synthetic samples for both classes
# =========================================================

def generate_diffusion_samples(
    percentage,
    X_train_original,
    y_train_original,
    diffusion_model,
    diffusion_scaler
):

    synthetic_features = []
    synthetic_labels = []

    for class_label in [0, 1]:

        class_count = int(
            (y_train_original == class_label).sum()
        )

        number_to_generate = int(
            round(class_count * percentage / 100.0)
        )

        if number_to_generate == 0:
            continue

        print(
            f"Generating {number_to_generate} synthetic samples "
            f"for class {class_label} at {percentage}%"
        )

        generated_scaled = diffusion_model.sample(
            number_of_samples=number_to_generate,
            class_label=class_label
        )

        generated_original_scale = (
            diffusion_scaler.inverse_transform(generated_scaled)
        )

        synthetic_features.append(generated_original_scale)

        synthetic_labels.append(
            np.full(number_to_generate, class_label, dtype=int)
        )

    X_synthetic = np.vstack(synthetic_features)
    y_synthetic = np.concatenate(synthetic_labels)

    X_augmented = np.vstack([
        X_train_original.to_numpy(),
        X_synthetic
    ])

    y_augmented = np.concatenate([
        y_train_original.to_numpy(),
        y_synthetic
    ])

    X_augmented_df = pd.DataFrame(
        X_augmented,
        columns=X_train_original.columns
    )

    return X_augmented_df, y_augmented


# =========================================================
# 10. Helpers for model training and evaluation
# =========================================================

def fit_model(model, X_fit, y_fit):
    """
    Fit a model.
    LightGBM receives a DataFrame directly.
    Other models use imputation + scaling pipeline.
    """

    if isinstance(model, LGBMClassifier):
        model.fit(X_fit, y_fit)
        return model

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", model)
    ])

    pipeline.fit(X_fit, y_fit)
    return pipeline


def get_probabilities(fitted_model, X_data):
    """Return positive-class probabilities for built-in and custom objectives.

    LightGBM's sklearn wrapper may return raw scores for a custom objective,
    rather than a two-column predict_proba array. Convert those raw logits
    to probabilities with the sigmoid function.
    """
    objective = fitted_model.get_params().get("objective", "binary")

    if callable(objective):
        raw_scores = fitted_model.predict(X_data, raw_score=True)
        return expit(np.asarray(raw_scores, dtype=np.float64))

    probabilities = fitted_model.predict_proba(X_data)
    probabilities = np.asarray(probabilities)

    # Defensive handling in case a LightGBM version returns a 1-D result.
    if probabilities.ndim == 1:
        return expit(probabilities)

    return probabilities[:, 1]


def evaluate_experiment(
    experiment_name,
    model_name,
    augmentation_percentage,
    fitted_model,
    threshold
):

    val_prob = get_probabilities(
        fitted_model,
        X_val_imp
    )

    test_prob = get_probabilities(
        fitted_model,
        X_test_imp
    )

    val_pred = (val_prob >= threshold).astype(int)
    test_pred = (test_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        test_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "Experiment": experiment_name,
        "Model": model_name,
        "Augmentation (%)": augmentation_percentage,
        "Threshold": threshold,

        "Validation Precision": precision_score(
            y_val, val_pred, zero_division=0
        ),
        "Validation Recall": recall_score(
            y_val, val_pred, zero_division=0
        ),
        "Validation F1": f1_score(
            y_val, val_pred, zero_division=0
        ),

        "Test Accuracy": accuracy_score(y_test, test_pred),
        "Test Precision": precision_score(
            y_test, test_pred, zero_division=0
        ),
        "Test Recall": recall_score(
            y_test, test_pred, zero_division=0
        ),
        "Test F1": f1_score(
            y_test, test_pred, zero_division=0
        ),
        "Test ROC-AUC": roc_auc_score(y_test, test_prob),

        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


# =========================================================
# 11. LightGBM loss-function ablation across augmentation levels
# =========================================================

# Losses compared:
# 1. logloss          : standard binary cross-entropy
# 2. weighted_logloss : weighted BCE evaluated with multiple alpha/beta pairs
# 3. focal            : focal loss
#
# alpha weights high-risk (label 1); beta weights low-risk (label 0).
# (alpha=1, beta=1) is equivalent to standard logloss, so it is omitted.

WEIGHTED_LOSS_CONFIGS = [
    (2.0, 1.0),
    (3.0, 1.0),
    (4.0, 1.0),
    (5.0, 1.0),
    (3.0, 2.0),
    (4.0, 2.0),
    (5.0, 2.0),
    (4.0, 3.0),
    (5.0, 3.0),
    (5.0, 4.0),
]

FOCAL_ALPHA = 0.75
FOCAL_GAMMA = 2.0

LOSS_FUNCTIONS = ["logloss", "focal"]


def make_weighted_bce_objective(alpha, beta):
    """Return weighted BCE gradients and Hessians for the specified class weights."""
    def weighted_bce_objective(y_true, raw_scores):
        y_true = np.asarray(y_true, dtype=np.float64)
        raw_scores = np.asarray(raw_scores, dtype=np.float64)
        probabilities = expit(raw_scores)

        sample_weights = np.where(y_true == 1, alpha, beta)
        gradients = sample_weights * (probabilities - y_true)
        hessians = sample_weights * probabilities * (1.0 - probabilities)

        return gradients, np.maximum(hessians, 1e-6)

    return weighted_bce_objective


def focal_loss_per_sample(raw_scores, y_true):
    """Compute binary focal loss for each sample."""
    y_true = np.asarray(y_true, dtype=np.float64)
    probabilities = np.clip(expit(raw_scores), 1e-7, 1.0 - 1e-7)

    positive_loss = (
        -FOCAL_ALPHA
        * ((1.0 - probabilities) ** FOCAL_GAMMA)
        * np.log(probabilities)
    )

    negative_loss = (
        -(1.0 - FOCAL_ALPHA)
        * (probabilities ** FOCAL_GAMMA)
        * np.log(1.0 - probabilities)
    )

    return np.where(y_true == 1, positive_loss, negative_loss)


def focal_objective(y_true, raw_scores):
    """
    Focal-loss gradients and approximate Hessians.
    Numerical differentiation is used for the second derivative.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    raw_scores = np.asarray(raw_scores, dtype=np.float64)

    epsilon = 1e-4
    loss_plus = focal_loss_per_sample(raw_scores + epsilon, y_true)
    loss_current = focal_loss_per_sample(raw_scores, y_true)
    loss_minus = focal_loss_per_sample(raw_scores - epsilon, y_true)

    gradients = (loss_plus - loss_minus) / (2.0 * epsilon)
    hessians = (
        loss_plus - 2.0 * loss_current + loss_minus
    ) / (epsilon ** 2)

    return gradients, np.maximum(hessians, 1e-6)


def create_lgbm_for_loss(loss_name, alpha=None, beta=None):
    """Create a fresh LightGBM model for a specified objective/configuration."""
    if loss_name == "logloss":
        objective = "binary"
    elif loss_name == "weighted_logloss":
        if alpha is None or beta is None:
            raise ValueError("alpha and beta are required for weighted_logloss")
        objective = make_weighted_bce_objective(alpha, beta)
    elif loss_name == "focal":
        objective = focal_objective
    else:
        raise ValueError(f"Unsupported loss function: {loss_name}")

    return LGBMClassifier(
        objective=objective,
        n_estimators=200,
        learning_rate=0.05,
        random_state=RANDOM_STATE,
        verbosity=-1,
        n_jobs=-1
    )


# Store experiment results and fitted models
lgbm_ablation_results = []
lgbm_ablation_models = {}

for percentage in AUGMENTATION_PERCENTAGES:

    print(f"\\n===== LightGBM | augmentation={percentage}% =====")

    # Generate synthetic data once for each augmentation percentage.
    X_augmented, y_augmented = generate_diffusion_samples(
        percentage=percentage,
        X_train_original=X_train_imp,
        y_train_original=y_train,
        diffusion_model=diffusion_model,
        diffusion_scaler=diffusion_scaler
    )

    print("Augmented training shape:", X_augmented.shape)
    print("Augmented class counts:")
    print(pd.Series(y_augmented).value_counts().sort_index())

    # Standard logloss and focal loss, plus each weighted-logloss pair.
    experiment_configs = [
        (loss_name, None, None, loss_name)
        for loss_name in LOSS_FUNCTIONS
    ]
    experiment_configs.extend(
        (
            "weighted_logloss",
            alpha,
            beta,
            f"weighted_logloss_alpha{alpha:g}_beta{beta:g}"
        )
        for alpha, beta in WEIGHTED_LOSS_CONFIGS
    )

    for loss_name, alpha, beta, config_name in experiment_configs:

        print(
            f"\\nTraining LightGBM: augmentation={percentage}%, "
            f"configuration={config_name}"
        )

        model = create_lgbm_for_loss(loss_name, alpha=alpha, beta=beta)
        model.fit(X_augmented, y_augmented)

        result = evaluate_experiment(
            experiment_name=f"Diffusion_{config_name}",
            model_name="LightGBM",
            augmentation_percentage=percentage,
            fitted_model=model,
            threshold=DECISION_THRESHOLD
        )

        result["Loss Function"] = loss_name
        result["Alpha"] = alpha if loss_name == "weighted_logloss" else np.nan
        result["Beta"] = beta if loss_name == "weighted_logloss" else np.nan
        result["Configuration"] = config_name
        lgbm_ablation_results.append(result)

        lgbm_ablation_models[(percentage, config_name)] = model


# =========================================================
# 12. Save results and fitted LightGBM models
# =========================================================

results_df = pd.DataFrame(lgbm_ablation_results)

results_df = results_df.sort_values(
    by=["Validation Recall", "Validation Precision"],
    ascending=[False, False]
)

print("\n===== LightGBM Loss-Function Ablation Results =====\n")
print(results_df.to_string(index=False))

results_df.to_csv(
    "lightgbm_loss_augmentation_ablation_dataset1.csv",
    index=False
)

MODEL_DIR = Path("lightgbm_loss_ablation_models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

for (percentage, loss_name), fitted_model in lgbm_ablation_models.items():

    print("Current loss_name:", repr(loss_name))

    if "weighted" in str(loss_name).lower():
        # Save custom weighted-loss model in LightGBM native format
        model_path = MODEL_DIR / (
            f"LightGBM_{loss_name}_{percentage}pct.txt"
        )
        fitted_model.booster_.save_model(str(model_path))

    else:
        # Save standard logloss and focal models as pickle files
        model_path = MODEL_DIR / (
            f"LightGBM_{loss_name}_{percentage}pct.pkl"
        )
        joblib.dump(fitted_model, model_path)

    print(f"Saved model: {model_path}")

print("\nResults saved to: lightgbm_loss_augmentation_ablation.csv")
print(f"Models saved in: {MODEL_DIR.resolve()}")
