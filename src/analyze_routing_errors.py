
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = ROOT / "reports" / "pipeline_predictions.csv"
REPORTS_DIR = ROOT / "reports"

df = pd.read_csv(INPUT_PATH)

df["classification_correct"] = df["actual_gas"] == df["predicted_gas"]

MODEL_COLUMNS = {
    "Ridge": (
        "Global Ridge Regression",
        "Gas-specific Ridge Regression (true gas)",
        "Gas-specific Ridge Regression (predicted gas)",
    ),
    "Extra Trees": (
        "Global Extra Trees",
        "Gas-specific Extra Trees (true gas)",
        "Gas-specific Extra Trees (predicted gas)",
    ),
}


def metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


# --------------------------------------------------
# 1. CLASSIFIER PERFORMANCE BY GAS
# --------------------------------------------------

gas_rows = []

for gas, group in df.groupby("actual_gas"):
    gas_rows.append({
        "Gas": gas,
        "Measurements": len(group),
        "Classifier_Accuracy": group["classification_correct"].mean(),
    })

gas_accuracy = pd.DataFrame(gas_rows).sort_values(
    "Classifier_Accuracy"
)

gas_accuracy.to_csv(
    REPORTS_DIR / "routing_accuracy_by_gas.csv",
    index=False,
)

print("\nCLASSIFIER ACCURACY BY ACTUAL GAS")
print("=" * 65)
print(gas_accuracy.to_string(index=False))


# --------------------------------------------------
# 2. CLASSIFIER CONFUSION MATRIX
# --------------------------------------------------

confusion = pd.crosstab(
    df["actual_gas"],
    df["predicted_gas"],
    rownames=["Actual gas"],
    colnames=["Predicted gas"],
)

confusion.to_csv(
    REPORTS_DIR / "gas_routing_confusion_matrix.csv"
)

print("\nGAS ROUTING CONFUSION MATRIX")
print("=" * 65)
print(confusion)


# --------------------------------------------------
# 3. PERFORMANCE ON CORRECT VS INCORRECT ROUTING
# --------------------------------------------------

routing_rows = []

for model_name, (global_col, oracle_col, cascade_col) in MODEL_COLUMNS.items():

    for correct, group in df.groupby("classification_correct"):
        actual = group["actual_concentration_ppmv"]

        for approach, column in [
            ("Global model", global_col),
            ("Gas-specific oracle", oracle_col),
            ("Gas-specific predicted routing", cascade_col),
        ]:
            result = metrics(actual, group[column])

            routing_rows.append({
                "Regressor": model_name,
                "Routing": "Correct" if correct else "Incorrect",
                "Approach": approach,
                "Measurements": len(group),
                **result,
            })

routing_df = pd.DataFrame(routing_rows)

routing_df.to_csv(
    REPORTS_DIR / "routing_correct_vs_incorrect.csv",
    index=False,
)

print("\nPERFORMANCE: CORRECT VS INCORRECT CLASSIFICATION")
print("=" * 90)
print(routing_df.to_string(index=False))


# --------------------------------------------------
# 4. CASCADE PERFORMANCE BY ACTUAL GAS
# --------------------------------------------------

gas_model_rows = []

for gas, group in df.groupby("actual_gas"):

    actual = group["actual_concentration_ppmv"]

    for model_name, (global_col, oracle_col, cascade_col) in MODEL_COLUMNS.items():

        for approach, column in [
            ("Global", global_col),
            ("Oracle gas-specific", oracle_col),
            ("Predicted gas-specific", cascade_col),
        ]:
            result = metrics(actual, group[column])

            gas_model_rows.append({
                "Gas": gas,
                "Regressor": model_name,
                "Approach": approach,
                "Measurements": len(group),
                **result,
            })

gas_results = pd.DataFrame(gas_model_rows)

gas_results.to_csv(
    REPORTS_DIR / "regression_performance_by_gas.csv",
    index=False,
)

print("\nREGRESSION PERFORMANCE BY ACTUAL GAS")
print("=" * 90)
print(gas_results.to_string(index=False))


# --------------------------------------------------
# 5. OVERALL CLASSIFICATION SUMMARY
# --------------------------------------------------

print("\nROUTING SUMMARY")
print("=" * 65)
print(f"Correctly classified: {df['classification_correct'].sum()}")
print(f"Incorrectly classified: {(~df['classification_correct']).sum()}")
print(f"Classification accuracy: {df['classification_correct'].mean():.4f}")

print("\nReports saved in:", REPORTS_DIR)
print("Routing error analysis completed!")
