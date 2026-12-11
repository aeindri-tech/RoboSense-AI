
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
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

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "concentration_ppmv"
BATCH_COLUMN = "batch"

TRAIN_BATCHES = [1, 2, 3, 4, 5, 6, 7]
TEST_BATCHES = [8, 9, 10]

RANDOM_STATE = 42


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading gas sensor dataset...")

df = pd.read_csv(DATA_PATH)

metadata_columns = [
    "gas_class",
    "gas_name",
    "concentration_ppmv",
    "batch"
]

feature_columns = [
    column for column in df.columns
    if column not in metadata_columns
]

X = df[feature_columns]
y = df[TARGET_COLUMN]

train_mask = df[BATCH_COLUMN].isin(TRAIN_BATCHES)
test_mask = df[BATCH_COLUMN].isin(TEST_BATCHES)

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

test_df = df.loc[test_mask].copy()

print("\nDATASET INFORMATION")
print("-" * 50)

print("Total measurements:", len(df))
print("Number of sensor features:", len(feature_columns))
print("Training measurements:", len(X_train))
print("Testing measurements:", len(X_test))

print("\nTraining concentration summary:")
print(y_train.describe())

print("\nTesting concentration summary:")
print(y_test.describe())


# ============================================================
# 3. DEFINE REGRESSION MODELS
# ============================================================

print("\n" + "=" * 60)
print("DEFINING REGRESSION MODELS")
print("=" * 60)

models = {

    "Dummy Baseline": DummyRegressor(
        strategy="median"
    ),

    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression())
    ]),

    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=1.0))
    ]),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        min_samples_leaf=2
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        min_samples_leaf=2
    )
}

print("\nModels selected:")

for model_name in models:
    print("-", model_name)


# ============================================================
# 4. TRAIN AND EVALUATE MODELS
# ============================================================

print("\n" + "=" * 60)
print("TRAINING AND EVALUATING REGRESSION MODELS")
print("=" * 60)

results = []
trained_models = {}
predictions = {}

for model_name, model in models.items():

    print("\n" + "-" * 50)
    print("Training:", model_name)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    results.append({
        "model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    trained_models[model_name] = model
    predictions[model_name] = y_pred

    print(f"MAE:  {mae:.4f} ppmv")
    print(f"RMSE: {rmse:.4f} ppmv")
    print(f"R2:   {r2:.4f}")


# ============================================================
# 5. MODEL COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("REGRESSION MODEL COMPARISON")
print("=" * 60)

comparison_df = pd.DataFrame(results)

comparison_df = comparison_df.sort_values(
    by="MAE",
    ascending=True
).reset_index(drop=True)

print("\nModel comparison:")
print(comparison_df.to_string(index=False))

comparison_df.to_csv(
    REPORT_DIR / "regression_model_comparison.csv",
    index=False
)

print("\nSaved regression_model_comparison.csv")


# ============================================================
# 6. SELECT BEST MODEL
# ============================================================

best_model_name = comparison_df.iloc[0]["model"]

best_model = trained_models[best_model_name]
best_predictions = predictions[best_model_name]

best_mae = mean_absolute_error(
    y_test,
    best_predictions
)

best_rmse = np.sqrt(
    mean_squared_error(y_test, best_predictions)
)

best_r2 = r2_score(
    y_test,
    best_predictions
)

print("\n" + "=" * 60)
print("BEST REGRESSION MODEL")
print("=" * 60)

print("\nSelected model:", best_model_name)
print(f"MAE:  {best_mae:.4f} ppmv")
print(f"RMSE: {best_rmse:.4f} ppmv")
print(f"R2:   {best_r2:.4f}")

# Save the best model.
joblib.dump(
    best_model,
    MODEL_DIR / "best_concentration_regressor.joblib"
)

print("\nSaved best_concentration_regressor.joblib")

# Save all trained models.
for model_name, model in trained_models.items():

    filename = (
        model_name.lower()
        .replace(" ", "_")
        + "_regressor.joblib"
    )

    joblib.dump(
        model,
        MODEL_DIR / filename
    )

print("Saved all trained regression models.")


# ============================================================
# 7. SAVE PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("SAVING CONCENTRATION PREDICTIONS")
print("=" * 60)

prediction_df = test_df[
    ["gas_name", "concentration_ppmv", "batch"]
].copy()

prediction_df = prediction_df.rename(
    columns={
        "concentration_ppmv": "actual_concentration_ppmv"
    }
)

prediction_df["predicted_concentration_ppmv"] = (
    best_predictions
)

prediction_df["absolute_error_ppmv"] = np.abs(
    prediction_df["actual_concentration_ppmv"]
    - prediction_df["predicted_concentration_ppmv"]
)

prediction_df["prediction_error_ppmv"] = (
    prediction_df["predicted_concentration_ppmv"]
    - prediction_df["actual_concentration_ppmv"]
)

prediction_df.to_csv(
    REPORT_DIR / "concentration_predictions.csv",
    index=False
)

print("Saved concentration_predictions.csv")

print("\nSample predictions:")
print(prediction_df.head(10).to_string(index=False))


# ============================================================
# 8. PERFORMANCE ACROSS TEST BATCHES
# ============================================================

print("\n" + "=" * 60)
print("PERFORMANCE ACROSS TEST BATCHES")
print("=" * 60)

batch_results = []

for batch_number in TEST_BATCHES:

    batch_data = prediction_df[
        test_df[BATCH_COLUMN].values == batch_number
    ]

    actual = batch_data["actual_concentration_ppmv"]
    predicted = batch_data["predicted_concentration_ppmv"]

    batch_mae = mean_absolute_error(
        actual,
        predicted
    )

    batch_rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    batch_r2 = r2_score(actual, predicted)

    batch_results.append({
        "batch": batch_number,
        "measurements": len(batch_data),
        "MAE": batch_mae,
        "RMSE": batch_rmse,
        "R2": batch_r2
    })

batch_results_df = pd.DataFrame(batch_results)

print("\nBatch-wise regression performance:")
print(batch_results_df.to_string(index=False))

batch_results_df.to_csv(
    REPORT_DIR / "regression_batch_performance.csv",
    index=False
)

print("\nSaved regression_batch_performance.csv")


# ============================================================
# 9. ACTUAL VS PREDICTED CONCENTRATION
# ============================================================

print("\n" + "=" * 60)
print("GENERATING ACTUAL VS PREDICTED PLOT")
print("=" * 60)

actual = prediction_df["actual_concentration_ppmv"]
predicted = prediction_df["predicted_concentration_ppmv"]

plot_min = min(actual.min(), predicted.min())
plot_max = max(actual.max(), predicted.max())

plt.figure(figsize=(8, 7))

sns.scatterplot(
    x=actual,
    y=predicted,
    alpha=0.45
)

plt.plot(
    [plot_min, plot_max],
    [plot_min, plot_max],
    linestyle="--",
    label="Perfect prediction"
)

plt.title(f"Actual vs Predicted Concentration - {best_model_name}")
plt.xlabel("Actual Concentration (ppmv)")
plt.ylabel("Predicted Concentration (ppmv)")
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "actual_vs_predicted_concentration.png",
    dpi=300
)

plt.close()

print("Saved actual_vs_predicted_concentration.png")


# ============================================================
# 10. RESIDUAL ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("GENERATING RESIDUAL ANALYSIS")
print("=" * 60)

residuals = actual - predicted

plt.figure(figsize=(8, 6))

sns.scatterplot(
    x=predicted,
    y=residuals,
    alpha=0.45
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title("Residual Analysis")
plt.xlabel("Predicted Concentration (ppmv)")
plt.ylabel("Residual (Actual - Predicted)")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "regression_residuals.png",
    dpi=300
)

plt.close()

print("Saved regression_residuals.png")


# ============================================================
# 11. MODEL COMPARISON PLOT
# ============================================================

print("\n" + "=" * 60)
print("GENERATING MODEL COMPARISON PLOT")
print("=" * 60)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=comparison_df,
    x="model",
    y="MAE"
)

plt.title("Regression Model Comparison - MAE")
plt.xlabel("Regression Model")
plt.ylabel("Mean Absolute Error (ppmv)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "regression_model_comparison.png",
    dpi=300
)

plt.close()

print("Saved regression_model_comparison.png")


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("CONCENTRATION REGRESSION COMPLETED!")
print("=" * 60)

print("\nBest model:", best_model_name)

print(f"MAE:  {best_mae:.4f} ppmv")
print(f"RMSE: {best_rmse:.4f} ppmv")
print(f"R2:   {best_r2:.4f}")

print("\nTraining batches:", TRAIN_BATCHES)
print("Testing batches:", TEST_BATCHES)

print("\nModels saved in:")
print(MODEL_DIR)

print("\nReports saved in:")
print(REPORT_DIR)

print("\nGenerated regression reports:")

for file_path in sorted(REPORT_DIR.glob("*")):

    if (
        file_path.is_file()
        and (
            "regression" in file_path.name
            or "concentration_predictions" in file_path.name
            or "actual_vs_predicted" in file_path.name
        )
    ):
        print(" -", file_path.name)

print("\nALL REGRESSION TASKS COMPLETED!")
