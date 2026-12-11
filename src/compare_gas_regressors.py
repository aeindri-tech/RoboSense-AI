
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "raw" / "gas_sensor_clean.csv"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

RIDGE_PATH = MODEL_DIR / "ridge_regression_regressor.joblib"
EXTRA_TREES_PATH = MODEL_DIR / "extra_trees_regressor.joblib"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "concentration_ppmv"
GAS_COLUMN = "gas_name"
BATCH_COLUMN = "batch"

TRAIN_BATCHES = [1, 2, 3, 4, 5, 6, 7]
TEST_BATCHES = [8, 9, 10]

RANDOM_STATE = 42


# ============================================================
# 2. LOAD DATA AND EXISTING GLOBAL MODELS
# ============================================================

print("\nLoading dataset and existing regression models...")

df = pd.read_csv(DATA_PATH)

global_ridge = joblib.load(RIDGE_PATH)
global_extra_trees = joblib.load(EXTRA_TREES_PATH)

metadata_columns = [
    "gas_class",
    "gas_name",
    "concentration_ppmv",
    "batch"
]

feature_columns = [
    col for col in df.columns
    if col not in metadata_columns
]

X = df[feature_columns]
y = df[TARGET_COLUMN]

train_mask = df[BATCH_COLUMN].isin(TRAIN_BATCHES)
test_mask = df[BATCH_COLUMN].isin(TEST_BATCHES)

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

train_df = df.loc[train_mask]
test_df = df.loc[test_mask].copy()

gas_names = sorted(df[GAS_COLUMN].unique())

print("\nDATASET INFORMATION")
print("-" * 50)

print("Total measurements:", len(df))
print("Sensor features:", len(feature_columns))
print("Training measurements:", len(X_train))
print("Testing measurements:", len(X_test))
print("Gas classes:", gas_names)


# ============================================================
# 3. EVALUATION HELPER
# ============================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# ============================================================
# 4. EVALUATE EXISTING GLOBAL MODELS
# ============================================================

print("\n" + "=" * 60)
print("1. EXISTING GLOBAL MODEL PREDICTIONS")
print("=" * 60)

global_predictions = {
    "Global Ridge": global_ridge.predict(X_test),
    "Global Extra Trees": global_extra_trees.predict(X_test)
}

all_predictions = {}

for model_name, prediction in global_predictions.items():

    all_predictions[model_name] = pd.Series(
        prediction,
        index=y_test.index
    )

    metrics = calculate_metrics(
        y_test,
        prediction
    )

    print(f"\n{model_name}")
    print(f"MAE:  {metrics['MAE']:.4f} ppmv")
    print(f"RMSE: {metrics['RMSE']:.4f} ppmv")
    print(f"R2:   {metrics['R2']:.4f}")


# ============================================================
# 5. TRAIN GAS-SPECIFIC REGRESSION MODELS
# ============================================================

print("\n" + "=" * 60)
print("2. TRAINING GAS-SPECIFIC MODELS")
print("=" * 60)

gas_specific_models = {}

gas_specific_predictions = {
    "Gas-specific Ridge": pd.Series(
        index=y_test.index,
        dtype=float
    ),

    "Gas-specific Extra Trees": pd.Series(
        index=y_test.index,
        dtype=float
    )
}

for gas in gas_names:

    print("\n" + "-" * 50)
    print("Gas:", gas)

    gas_train_mask = train_df[GAS_COLUMN] == gas
    gas_test_mask = test_df[GAS_COLUMN] == gas

    X_gas_train = X_train.loc[gas_train_mask]
    y_gas_train = y_train.loc[gas_train_mask]

    X_gas_test = X_test.loc[gas_test_mask]

    print("Training measurements:", len(X_gas_train))
    print("Testing measurements:", len(X_gas_test))

    if len(X_gas_train) < 2 or len(X_gas_test) < 2:
        print("Insufficient samples. Skipping this gas.")
        continue

    # ------------------------------
    # Gas-specific Ridge Regression
    # ------------------------------

    ridge_model = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=1.0))
    ])

    ridge_model.fit(
        X_gas_train,
        y_gas_train
    )

    ridge_predictions = ridge_model.predict(
        X_gas_test
    )

    gas_specific_predictions[
        "Gas-specific Ridge"
    ].loc[X_gas_test.index] = ridge_predictions

    gas_specific_models[
        ("Ridge Regression", gas)
    ] = ridge_model

    # ------------------------------
    # Gas-specific Extra Trees
    # ------------------------------

    extra_trees_model = ExtraTreesRegressor(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        min_samples_leaf=2
    )

    extra_trees_model.fit(
        X_gas_train,
        y_gas_train
    )

    extra_trees_predictions = extra_trees_model.predict(
        X_gas_test
    )

    gas_specific_predictions[
        "Gas-specific Extra Trees"
    ].loc[X_gas_test.index] = extra_trees_predictions

    gas_specific_models[
        ("Extra Trees", gas)
    ] = extra_trees_model

    # ------------------------------
    # Print gas-wise results
    # ------------------------------

    actual_gas = y_test.loc[X_gas_test.index]

    ridge_metrics = calculate_metrics(
        actual_gas,
        ridge_predictions
    )

    extra_metrics = calculate_metrics(
        actual_gas,
        extra_trees_predictions
    )

    print("\nRidge Regression:")
    print(f"MAE:  {ridge_metrics['MAE']:.4f}")
    print(f"RMSE: {ridge_metrics['RMSE']:.4f}")
    print(f"R2:   {ridge_metrics['R2']:.4f}")

    print("\nExtra Trees:")
    print(f"MAE:  {extra_metrics['MAE']:.4f}")
    print(f"RMSE: {extra_metrics['RMSE']:.4f}")
    print(f"R2:   {extra_metrics['R2']:.4f}")


# ============================================================
# 6. SAVE GAS-SPECIFIC MODELS
# ============================================================

print("\n" + "=" * 60)
print("3. SAVING GAS-SPECIFIC MODELS")
print("=" * 60)

joblib.dump(
    gas_specific_models,
    MODEL_DIR / "gas_specific_regressors.joblib"
)

print("Saved gas_specific_regressors.joblib")


# ============================================================
# 7. OVERALL MODEL COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("4. OVERALL MODEL COMPARISON")
print("=" * 60)

all_predictions.update(gas_specific_predictions)

comparison_results = []

for model_name, prediction_series in all_predictions.items():

    valid_mask = prediction_series.notna()

    actual = y_test.loc[valid_mask]
    predicted = prediction_series.loc[valid_mask]

    metrics = calculate_metrics(
        actual,
        predicted
    )

    comparison_results.append({
        "model": model_name,
        "measurements": len(actual),
        **metrics
    })

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    by="MAE"
).reset_index(drop=True)

print("\nOverall comparison:")
print(comparison_df.to_string(index=False))

comparison_df.to_csv(
    REPORT_DIR / "gas_specific_regression_comparison.csv",
    index=False
)

print("\nSaved gas_specific_regression_comparison.csv")


# ============================================================
# 8. GAS-WISE COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("5. GAS-WISE MODEL COMPARISON")
print("=" * 60)

gas_results = []

for gas in gas_names:

    gas_indices = test_df.index[
        test_df[GAS_COLUMN] == gas
    ]

    actual = y_test.loc[gas_indices]

    for model_name, prediction_series in all_predictions.items():

        predicted = prediction_series.loc[gas_indices]

        if predicted.isna().any():
            continue

        metrics = calculate_metrics(
            actual,
            predicted
        )

        gas_results.append({
            "gas_name": gas,
            "model": model_name,
            "measurements": len(actual),
            **metrics
        })

gas_results_df = pd.DataFrame(gas_results)

print("\nGas-wise results:")
print(gas_results_df.to_string(index=False))

gas_results_df.to_csv(
    REPORT_DIR / "gas_specific_regression_by_gas.csv",
    index=False
)

print("\nSaved gas_specific_regression_by_gas.csv")


# ============================================================
# 9. SAVE ALL MODEL PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("6. SAVING PREDICTIONS")
print("=" * 60)

prediction_df = test_df[
    [GAS_COLUMN, TARGET_COLUMN, BATCH_COLUMN]
].copy()

prediction_df = prediction_df.rename(
    columns={
        TARGET_COLUMN: "actual_concentration_ppmv"
    }
)

for model_name, prediction_series in all_predictions.items():

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    prediction_df[
        safe_name + "_prediction"
    ] = prediction_series

prediction_df.to_csv(
    REPORT_DIR / "gas_specific_regression_predictions.csv",
    index=False
)

print("Saved gas_specific_regression_predictions.csv")


# ============================================================
# 10. VISUALIZE OVERALL MAE COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("7. GENERATING COMPARISON PLOT")
print("=" * 60)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=comparison_df,
    x="model",
    y="MAE"
)

plt.title("Global vs Gas-Specific Regression - MAE")
plt.xlabel("Regression Approach")
plt.ylabel("Mean Absolute Error (ppmv)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "gas_specific_regression_comparison.png",
    dpi=300
)

plt.close()

print("Saved gas_specific_regression_comparison.png")


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("GAS-SPECIFIC REGRESSION EXPERIMENT COMPLETED!")
print("=" * 60)

print("\nModel ranking by MAE:")

for rank, row in comparison_df.iterrows():

    print(
        f"{rank + 1}. {row['model']} "
        f"| MAE: {row['MAE']:.4f} ppmv "
        f"| RMSE: {row['RMSE']:.4f} ppmv "
        f"| R2: {row['R2']:.4f}"
    )

print("\nModels saved in:")
print(MODEL_DIR)

print("\nReports saved in:")
print(REPORT_DIR)

print("\nALL GAS-SPECIFIC EXPERIMENTS COMPLETED!")
