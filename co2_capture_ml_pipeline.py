# ============================================================================
# END-TO-END MACHINE LEARNING PIPELINE
# Chemical Engineering Application: CO2 Capture on Amine-Functionalised
# Solid Sorbents
#
# Course : ChE442 Machine Learning for Chemical Engineering
# Task   : Regression - predict CO2 Capacity (mmol/g)
#
# Deliverables produced by this script:
#   outputs/model_comparison.csv
#   outputs/feature_importance.csv
#   outputs/best_model.joblib
#   outputs/model_metadata.json
#   outputs/engineering_summary.txt
#   outputs/plots/*.png
#
# DATA LEAKAGE CONTROL:
#   1. Rows are cleaned, then split 80/20 BEFORE any fitting.
#   2. Median/mode imputation, scaling and one-hot encoding are fitted on
#      X_train only (inside a scikit-learn Pipeline).
#   3. Columns that are identifiers or post-adsorption outcomes are removed
#      before modelling (DOI, Amine Efficiency, saturation times, stability
#      metrics). Justification is printed in the leakage audit.
# ============================================================================

import json
import os
import warnings
from pathlib import Path

# Ensure parallel cross-validation workers also ignore the expected
# "unknown category in this fold" warning.
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    cross_val_score,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_CANDIDATES = [
    BASE_DIR / "dataset.csv",
    BASE_DIR.parent / "Data set for ML proj" / "dataset.xlsx",
    Path.home() / "Downloads" / "Study" / "VS code" / "Data set for ML proj" / "dataset.xlsx",
]

TARGET = "CO2 Capacity (mmol/g)"
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
N_JOBS = int(
    os.environ.get(
        "CO2_PIPELINE_N_JOBS",
        str(max((os.cpu_count() or 2) - 1, 1)),
    )
)
if N_JOBS == 0 or N_JOBS < -1:
    raise ValueError("CO2_PIPELINE_N_JOBS must be -1 or a positive integer.")

# Columns removed before modelling, with the engineering/statistical reason.
LEAKAGE_AND_USELESS_COLUMNS = {
    "DOI": "literature identifier - memorisation, not a physical input",
    "Amine Efficiency (mmol/mmol)": "algebraically derived from the target (capacity / N content) - direct leakage",
    "Time to Half Saturation (min)": "post-adsorption kinetic outcome - leakage",
    "Time to 90% Saturation (min)": "post-adsorption kinetic outcome - leakage",
    "Heat of Adsorption (kJ/mmol)": "96.9% missing + measured outcome",
    "Weight Loss Stability (%)": "96.0% missing + post-cycling outcome",
    "Desorption Temperature (℃)": "83.8% missing + regeneration condition, not adsorption input",
    "Capacity Loss Stability (%)": "83.8% missing + post-cycling outcome",
    "Cycle Number": "83.8% missing + post-cycling condition",
}


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def pretty_label(label):
    """Make column names safe for matplotlib fonts (no missing glyphs)."""
    return (
        str(label)
        .replace("℃", "°C")
        .replace("cm3g-1", "cm³/g")
        .replace("m2g-1", "m²/g")
    )


def metrics_row(name, split, y_true, y_pred):
    return {
        "Model": name,
        "Split": split,
        "R2": r2_score(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
    }


# ============================================================================
# STEP 1 - LOAD DATA
# ============================================================================
dataset_path = next((path for path in DATASET_CANDIDATES if path.exists()), None)
if dataset_path is None:
    raise FileNotFoundError(
        "dataset.csv not found. Place it next to this script or keep the "
        "original 'Data set for ML proj/dataset.xlsx' folder structure."
    )

if dataset_path.suffix.lower() == ".csv":
    dataset = pd.read_csv(dataset_path)
else:
    dataset = pd.read_excel(dataset_path)

dataset.columns = [str(column).strip() for column in dataset.columns]
dataset = dataset.loc[:, ~dataset.columns.str.startswith("Unnamed")]

section("STEP 1: DATA LOADING & INITIAL EXPLORATION")
print("Data source:", dataset_path)
print("Raw shape:", dataset.shape)
print("\nFirst 5 rows:")
print(dataset.head().to_string())
print("\nData types:")
print(dataset.dtypes.to_string())
print("\nMissing values (raw, '-' counted as missing):")
raw_missing = dataset.replace("-", np.nan).isnull().sum().sort_values(ascending=False)
print(raw_missing.to_string())
print("\nDuplicate rows:", int(dataset.duplicated().sum()))

# ============================================================================
# STEP 2 - CLEANING: '-' TO NaN, DUPLICATES, MISSING TARGET
# ============================================================================
section("STEP 2: DATA CLEANING")

rows_before = len(dataset)

object_columns = dataset.select_dtypes(include="object").columns
for column in object_columns:
    dataset[column] = dataset[column].apply(
        lambda value: np.nan if isinstance(value, str) and value.strip() in {"-", ""} else value
    )

# The CSV stores some numeric columns as text (e.g. "0.72"). Coerce every
# non-categorical column to numeric so the target and descriptors are usable.
non_numeric_columns = {
    "Support",
    "Amine 1 or Additive 1",
    "1°, 2°, 3° Amine Ratio",
    "Amine 2 or Additve 2",
    "Addtive 3",
    "DOI",
}
for column in dataset.columns:
    if column not in non_numeric_columns:
        dataset[column] = pd.to_numeric(dataset[column], errors="coerce")

duplicates = int(dataset.duplicated().sum())
dataset = dataset.drop_duplicates().reset_index(drop=True)

target_missing = int(dataset[TARGET].isnull().sum())
dataset = dataset.dropna(subset=[TARGET]).reset_index(drop=True)

print(f"Rows before cleaning            : {rows_before}")
print(f"Duplicate rows removed          : {duplicates}")
print(f"Rows with missing target removed: {target_missing}")
print(f"Rows available for modelling    : {len(dataset)}")

# ============================================================================
# STEP 3 - LEAKAGE AUDIT AND COLUMN REMOVAL
# ============================================================================
section("STEP 3: LEAKAGE AUDIT")

print("Removed columns and reasons:")
for column, reason in LEAKAGE_AND_USELESS_COLUMNS.items():
    print(f"  - {column:38s} {reason}")

dataset = dataset.drop(columns=list(LEAKAGE_AND_USELESS_COLUMNS.keys()))

# Any column still above 50% missing is not usable for a 1335-row dataset.
missing_fraction = dataset.isnull().mean()
high_missing = missing_fraction[missing_fraction > 0.50].index.tolist()
if high_missing:
    print(f"\nAdditional columns dropped (>50% missing): {high_missing}")
    dataset = dataset.drop(columns=high_missing)

print(f"\nShape after leakage/coverage filtering: {dataset.shape}")

# ============================================================================
# STEP 4 - FEATURE ENGINEERING
# ============================================================================
section("STEP 4: FEATURE ENGINEERING")

# The amine ratio is stored as a string such as "1.81:1.52:1".
# Convert it to three fractions (1°, 2°, 3°) that sum to 1.
def parse_amine_ratio(value):
    if pd.isna(value):
        return np.nan, np.nan, np.nan
    parts = [float(part) for part in str(value).strip().split(":")]
    if len(parts) != 3:
        return np.nan, np.nan, np.nan
    total = sum(parts)
    if total <= 0:
        return np.nan, np.nan, np.nan
    return tuple(part / total for part in parts)


ratio_columns = ["Amine_Fraction_1", "Amine_Fraction_2", "Amine_Fraction_3"]
dataset[ratio_columns] = dataset["1°, 2°, 3° Amine Ratio"].apply(
    lambda value: pd.Series(parse_amine_ratio(value))
)
dataset = dataset.drop(columns=["1°, 2°, 3° Amine Ratio"])

# "0" means "no second amine / no additive" - make that an explicit category.
for column in ["Amine 2 or Additve 2", "Addtive 3"]:
    dataset[column] = dataset[column].apply(
        lambda value: "None" if str(value).strip() in {"0", "0.0"} else value
    )

print("Engineered features:")
print("  Amine_Fraction_1/2/3 = normalised 1°:2°:3° amine ratio (sum = 1)")
print("  '0' in Amine 2 / Additive 3 mapped to the explicit category 'None'")
print("\nFeature columns after engineering:")
print(list(dataset.drop(columns=[TARGET]).columns))

# ============================================================================
# STEP 5 - MISSING VALUES AND OUTLIER AUDIT
# ============================================================================
section("STEP 5: MISSING VALUES & OUTLIER AUDIT")

X = dataset.drop(columns=[TARGET]).copy()
y = dataset[TARGET].copy()

missing_table = pd.DataFrame({
    "Missing": X.isnull().sum(),
    "Percent": (X.isnull().mean() * 100).round(2),
})
print(missing_table[missing_table["Missing"] > 0].to_string())
print("\nImputation (fitted on X_train only): median for numeric, mode for categorical.")

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()

outlier_rows = []
for column in numeric_features:
    q1, q3 = X[column].quantile(0.25), X[column].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    count = int(((X[column] < lower) | (X[column] > upper)).sum())
    outlier_rows.append({"Feature": column, "IQR_Outliers": count})

outlier_table = pd.DataFrame(outlier_rows).sort_values("IQR_Outliers", ascending=False)
print("\nIQR outlier counts (kept - genuine material/process diversity, not sensor noise):")
print(outlier_table.to_string(index=False))

# ============================================================================
# STEP 6 - TRAIN/TEST SPLIT (RAW DATA, BEFORE ANY FITTING)
# ============================================================================
section("STEP 6: TRAIN/TEST SPLIT")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples    : {X_test.shape[0]}")
print(f"Numeric features    : {len(numeric_features)}")
print(f"Categorical features: {len(categorical_features)}")
print("Split performed before imputation/scaling/encoding (no leakage).")

# ============================================================================
# STEP 7 - PREPROCESSING PIPELINE
# ============================================================================
section("STEP 7: PREPROCESSING PIPELINE")

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

print("Numeric    : median imputation -> StandardScaler")
print("Categorical: mode imputation -> OneHotEncoder(handle_unknown='ignore', drop='first')")
print("All steps are fitted inside the model pipeline on X_train only.")

# ============================================================================
# STEP 8 - BASELINE MODELS
# ============================================================================
section("STEP 8: BASELINE MODELS")

ridge_baseline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge(alpha=1.0)),
])

rf_baseline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=N_JOBS)),
])

baselines = {
    "Ridge Regression (baseline)": ridge_baseline,
    "Random Forest (default)": rf_baseline,
}

comparison_rows = []
for name, model in baselines.items():
    model.fit(X_train, y_train)
    comparison_rows.append(metrics_row(name, "Train", y_train, model.predict(X_train)))
    comparison_rows.append(metrics_row(name, "Test", y_test, model.predict(X_test)))
    print(f"Trained: {name}")

# ============================================================================
# STEP 9 - HYPERPARAMETER OPTIMISATION
# ============================================================================
section("STEP 9: HYPERPARAMETER OPTIMISATION (RANDOM FOREST)")

tuning_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(random_state=0, n_jobs=1)),
])

param_distributions = {
    "model__n_estimators": [300, 500],
    "model__max_depth": [None, 20, 30, 40],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": [0.3, 0.5, 0.7, 1.0],
}

search = RandomizedSearchCV(
    tuning_pipeline,
    param_distributions=param_distributions,
    n_iter=12,
    cv=3,
    scoring="neg_root_mean_squared_error",
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS,
    verbose=2,
)
print(
    f"Running {search.n_iter * search.cv} cross-validation fits "
    f"using {N_JOBS} worker(s)..."
)
search.fit(X_train, y_train)

best_model = search.best_estimator_
print("Best hyperparameters:")
for key, value in search.best_params_.items():
    print(f"  {key}: {value}")
print(f"Best cross-validation RMSE: {-search.best_score_:.4f} mmol/g")

comparison_rows.append(metrics_row("Random Forest (optimised)", "Train", y_train, best_model.predict(X_train)))
comparison_rows.append(metrics_row("Random Forest (optimised)", "Test", y_test, best_model.predict(X_test)))

# 5-fold cross-validation on the training set for the two main candidates.
cv = cross_val_score(
    ridge_baseline, X_train, y_train, cv=CV_FOLDS,
    scoring="neg_root_mean_squared_error", n_jobs=N_JOBS,
)
cv_rf = cross_val_score(
    best_model, X_train, y_train, cv=CV_FOLDS,
    scoring="neg_root_mean_squared_error", n_jobs=N_JOBS,
)
print(f"\n{CV_FOLDS}-fold CV RMSE - Ridge baseline : {-cv.mean():.4f} +/- {cv.std():.4f}")
print(f"{CV_FOLDS}-fold CV RMSE - Optimised RF   : {-cv_rf.mean():.4f} +/- {cv_rf.std():.4f}")

# ============================================================================
# STEP 10 - MODEL COMPARISON
# ============================================================================
section("STEP 10: MODEL COMPARISON")

comparison = pd.DataFrame(comparison_rows)
comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
print(f"\nSaved to: {OUTPUT_DIR / 'model_comparison.csv'}")

best_test = comparison[
    (comparison["Model"] == "Random Forest (optimised)") & (comparison["Split"] == "Test")
].iloc[0]
ridge_test = comparison[
    (comparison["Model"] == "Ridge Regression (baseline)") & (comparison["Split"] == "Test")
].iloc[0]

improvement_r2 = best_test["R2"] - ridge_test["R2"]
improvement_rmse = ridge_test["RMSE"] - best_test["RMSE"]

print(f"\nOptimised vs baseline: Delta R2 = +{improvement_r2:.4f}, "
      f"Delta RMSE = -{improvement_rmse:.4f} mmol/g")

# ============================================================================
# STEP 11 - FEATURE IMPORTANCE
# ============================================================================
section("STEP 11: FEATURE IMPORTANCE")

fitted_preprocessor = best_model.named_steps["preprocessor"]
fitted_rf = best_model.named_steps["model"]
encoded_names = fitted_preprocessor.get_feature_names_out()
importances = fitted_rf.feature_importances_

aggregated = {}
for name, value in zip(encoded_names, importances):
    if name.startswith("num__"):
        label = name.replace("num__", "")
    else:
        body = name.replace("cat__", "")
        label = next(
            (column for column in categorical_features if body.startswith(column + "_")),
            body,
        )
    aggregated[label] = aggregated.get(label, 0.0) + float(value)

importance_table = (
    pd.DataFrame({"Feature": list(aggregated.keys()), "Importance": list(aggregated.values())})
    .sort_values("Importance", ascending=False)
    .reset_index(drop=True)
)
importance_table["Importance_Percent"] = importance_table["Importance"] * 100
importance_table.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

print("Aggregated feature importance (top 15):")
print(importance_table.head(15).to_string(index=False, float_format=lambda value: f"{value:.4f}"))

# ============================================================================
# STEP 12 - VISUALISATIONS
# ============================================================================
section("STEP 12: VISUALISATIONS")

sns.set_theme(style="whitegrid", context="notebook")

# 12.1 Target distribution
plt.figure(figsize=(9, 5))
sns.histplot(y, bins=35, kde=True, color="seagreen", edgecolor="black")
plt.axvline(y.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean = {y.mean():.2f}")
plt.axvline(y.median(), color="orange", linestyle="--", linewidth=2, label=f"Median = {y.median():.2f}")
plt.xlabel("CO2 Capacity (mmol/g)", fontsize=12, fontweight="bold")
plt.ylabel("Frequency")
plt.title("Distribution of CO2 Capacity", fontsize=14, fontweight="bold")
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "01_target_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

# 12.2 Missing values before cleaning (top 12)
plt.figure(figsize=(10, 5))
raw_missing.head(12).plot(kind="bar", color="indianred", edgecolor="black")
plt.ylabel("Missing values")
plt.title("Missing Values by Column (raw data)", fontsize=14, fontweight="bold")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "02_missing_values.png", dpi=150, bbox_inches="tight")
plt.close()

# 12.3 Correlation heatmap (numeric features + target)
numeric_with_target = dataset[numeric_features + [TARGET]]
correlation_matrix = numeric_with_target.corr()
correlation_matrix.index = [pretty_label(column) for column in correlation_matrix.index]
correlation_matrix.columns = [pretty_label(column) for column in correlation_matrix.columns]

plt.figure(figsize=(12, 9))
sns.heatmap(
    correlation_matrix, cmap="coolwarm", center=0, annot=False,
    linewidths=0.5, linecolor="white",
    cbar_kws={"label": "Correlation Coefficient"},
)
plt.title("Correlation Matrix - Numeric Variables", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "03_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()

# 12.4 Parity plot - optimised model
y_pred_test = best_model.predict(X_test)
y_pred_train = best_model.predict(X_train)

plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred_test, color="steelblue", alpha=0.75, edgecolors="black", label="Test data")
limits = [min(y_test.min(), y_pred_test.min()) - 0.2, max(y_test.max(), y_pred_test.max()) + 0.2]
plt.plot(limits, limits, "r--", linewidth=2, label="Perfect prediction")
plt.xlabel("Actual CO2 Capacity (mmol/g)", fontsize=12, fontweight="bold")
plt.ylabel("Predicted CO2 Capacity (mmol/g)", fontsize=12, fontweight="bold")
plt.title(f"Parity Plot - Optimised Random Forest\nTest R2 = {best_test['R2']:.4f}", fontsize=13, fontweight="bold")
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "04_parity_plot.png", dpi=150, bbox_inches="tight")
plt.close()

# 12.5 Residual plot
residuals = y_test - y_pred_test
plt.figure(figsize=(8, 5))
plt.scatter(y_pred_test, residuals, color="purple", alpha=0.75, edgecolors="black")
plt.axhline(0, color="red", linestyle="--", linewidth=2)
plt.xlabel("Predicted CO2 Capacity (mmol/g)", fontsize=12, fontweight="bold")
plt.ylabel("Residual (Actual - Predicted)", fontsize=12, fontweight="bold")
plt.title("Residual Plot - Test Set", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "05_residuals.png", dpi=150, bbox_inches="tight")
plt.close()

# 12.6 Model comparison
test_comparison = comparison[comparison["Split"] == "Test"].reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for axis, metric in zip(axes, ["R2", "RMSE"]):
    bars = axis.bar(
        test_comparison["Model"], test_comparison[metric],
        color=["steelblue", "orange", "green"], edgecolor="black",
    )
    for bar, value in zip(bars, test_comparison[metric]):
        axis.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}",
                  ha="center", va="bottom", fontweight="bold")
    axis.set_title(f"Test {metric}", fontsize=12, fontweight="bold")
    axis.tick_params(axis="x", rotation=15)
    axis.grid(axis="y", alpha=0.3)
fig.suptitle("Baseline vs Optimised Model", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "06_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

# 12.7 Aggregated feature importance
top_importance = importance_table.head(15).sort_values("Importance")
plt.figure(figsize=(10, 6))
plt.barh(
    [pretty_label(feature) for feature in top_importance["Feature"]],
    top_importance["Importance"],
    color="teal",
    edgecolor="black",
)
plt.xlabel("Aggregated Importance", fontsize=12, fontweight="bold")
plt.title("What Controls CO2 Capacity? (Random Forest)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "07_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

# 12.8 One-dimensional sensitivity (partial dependence) for key variables
sensitivity_features = [
    "Organic Content on Adsorbent Basis (%)",
    "N Content on Adsorbent Basis (mmol/g)",
    "Pore Volume of Solid Support (cm3g-1)",
    "Adsorption Temperature (℃)",
]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for axis, feature in zip(axes.ravel(), sensitivity_features):
    grid = np.linspace(X[feature].quantile(0.05), X[feature].quantile(0.95), 40)
    reference = X_test.copy()
    mean_predictions = []
    for value in grid:
        reference[feature] = value
        mean_predictions.append(best_model.predict(reference).mean())
    axis.plot(grid, mean_predictions, color="darkgreen", linewidth=2.5)
    axis.set_xlabel(pretty_label(feature), fontsize=10, fontweight="bold")
    axis.set_ylabel("Mean predicted capacity (mmol/g)", fontsize=10)
    axis.set_title(pretty_label(feature), fontsize=10, fontweight="bold")
    axis.grid(alpha=0.3)
fig.suptitle("Model Sensitivity / Partial Dependence (Test Set)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "08_sensitivity_partial_dependence.png", dpi=150, bbox_inches="tight")
plt.close()

# 12.9 Learning curve (generalisation check)
train_sizes, train_scores, validation_scores = learning_curve(
    best_model, X_train, y_train, cv=3,
    train_sizes=np.linspace(0.2, 1.0, 4),
    scoring="neg_root_mean_squared_error", n_jobs=N_JOBS,
)
plt.figure(figsize=(8, 5))
plt.plot(train_sizes, -train_scores.mean(axis=1), "o-", color="blue", label="Training RMSE")
plt.plot(train_sizes, -validation_scores.mean(axis=1), "o-", color="red", label="Validation RMSE")
plt.xlabel("Training samples", fontsize=12, fontweight="bold")
plt.ylabel("RMSE (mmol/g)", fontsize=12, fontweight="bold")
plt.title("Learning Curve - Optimised Random Forest", fontsize=13, fontweight="bold")
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "09_learning_curve.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"All figures saved in: {PLOTS_DIR}")

# ============================================================================
# STEP 13 - SAVE MODEL AND METADATA
# ============================================================================
section("STEP 13: SAVE MODEL & METADATA")

joblib.dump(best_model, OUTPUT_DIR / "best_model.joblib")

metadata = {
    "target": TARGET,
    "feature_columns": list(X.columns),
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "best_params": {key: str(value) for key, value in search.best_params_.items()},
    "test_metrics": {
        "R2": float(best_test["R2"]),
        "RMSE": float(best_test["RMSE"]),
        "MAE": float(best_test["MAE"]),
    },
    "cv_rmse_optimised": float(-cv_rf.mean()),
    "cv_rmse_ridge": float(-cv.mean()),
    "train_rows": int(X_train.shape[0]),
    "test_rows": int(X_test.shape[0]),
}
with open(OUTPUT_DIR / "model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=2)

print(f"Model saved to: {OUTPUT_DIR / 'best_model.joblib'}")
print(f"Metadata saved to: {OUTPUT_DIR / 'model_metadata.json'}")

# ============================================================================
# STEP 14 - ENGINEERING INTERPRETATION
# ============================================================================
section("STEP 14: ENGINEERING INTERPRETATION")

summary_lines = [
    "CO2 CAPTURE ON AMINE-FUNCTIONALISED SOLIDS - MODEL SUMMARY",
    "=" * 60,
    f"Rows used: {len(dataset)} | Train: {len(X_train)} | Test: {len(X_test)}",
    f"Target: {TARGET} (mean = {y.mean():.3f}, std = {y.std():.3f} mmol/g)",
    "",
    "PERFORMANCE (test set)",
    f"  Ridge baseline : R2 = {ridge_test['R2']:.4f}, RMSE = {ridge_test['RMSE']:.4f}, MAE = {ridge_test['MAE']:.4f}",
    f"  Optimised RF   : R2 = {best_test['R2']:.4f}, RMSE = {best_test['RMSE']:.4f}, MAE = {best_test['MAE']:.4f}",
    f"  Improvement    : Delta R2 = +{improvement_r2:.4f}, Delta RMSE = -{improvement_rmse:.4f} mmol/g",
    "",
    "TOP DRIVERS",
]
for _, row in importance_table.head(8).iterrows():
    summary_lines.append(f"  {row['Feature']}: {row['Importance_Percent']:.1f}% of total importance")

summary_lines += [
    "",
    "PHYSICAL MEANING",
    "1. Organic content and N content dominate: they represent the amine loading",
    "   and the density of CO2-reactive nitrogen sites. More amine sites raise",
    "   capacity until steric/accessibility limits are reached.",
    "2. Pore volume and pore diameter are the next controls: they govern how",
    "   easily CO2 reaches the amine sites inside the support.",
    "3. Adsorption temperature shows a weak positive marginal trend in this",
    "   literature dataset (about +0.2 mmol/g from 30 to 100 C). This is the",
    "   opposite of the exothermic equilibrium expectation and is most likely",
    "   confounding: high-temperature tests were run on different, high-capacity",
    "   sorbents. It should not be read as a causal temperature effect.",
    "4. Higher CO2 concentration increases the driving force and therefore the",
    "   equilibrium capacity.",
    f"5. The test RMSE of {best_test['RMSE']:.3f} mmol/g is about "
    f"{best_test['RMSE'] / y.mean() * 100:.1f}% of the mean capacity; this is the",
    "   expected prediction uncertainty for a literature-mined dataset.",
    "6. The gap between Ridge and Random Forest shows that the capacity is",
    "   strongly non-linear in the material/process descriptors.",
    "",
    "LIMITATIONS",
    "- Data are compiled from many independent studies (52 DOIs); batch effects",
    "  and unreported variables remain.",
    "- Predictions are valid for interpolation inside the training ranges.",
    "- Feature importance is predictive, not causal.",
]
summary_text = "\n".join(summary_lines)
print(summary_text)
with open(OUTPUT_DIR / "engineering_summary.txt", "w") as file:
    file.write(summary_text + "\n")

# ============================================================================
# FINAL OUTPUT LIST
# ============================================================================
section("PIPELINE COMPLETE")
print(f"Model comparison : {OUTPUT_DIR / 'model_comparison.csv'}")
print(f"Feature importance: {OUTPUT_DIR / 'feature_importance.csv'}")
print(f"Best model        : {OUTPUT_DIR / 'best_model.joblib'}")
print(f"Plots             : {PLOTS_DIR}")
print(f"Summary           : {OUTPUT_DIR / 'engineering_summary.txt'}")
print("=" * 78)
