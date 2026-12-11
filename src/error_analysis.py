
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    f1_score
)


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "raw" / "gas_sensor_clean.csv"
MODEL_PATH = ROOT_DIR / "models" / "logistic_regression.joblib"
REPORT_DIR = ROOT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "gas_name"
BATCH_COLUMN = "batch"

TRAIN_BATCHES = [1, 2, 3, 4, 5, 6, 7]
TEST_BATCHES = [8, 9, 10]

GAS_NAMES = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene"
}


# ============================================================
# 2. LOAD DATASET AND MODEL
# ============================================================

print("\nLoading dataset and trained model...")

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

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

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

test_df = df.loc[test_mask].copy()

print("Dataset loaded:", df.shape)
print("Number of sensor features:", len(feature_columns))
print("Training measurements:", train_mask.sum())
print("Testing measurements:", test_mask.sum())


# ============================================================
# 3. PREDICTIONS AND OVERALL PERFORMANCE
# ============================================================

print("\n" + "=" * 60)
print("1. OVERALL MODEL PERFORMANCE")
print("=" * 60)

# The model predicts numeric labels (1 to 6).
# Convert them into gas names before comparing with y_test.

y_pred_numeric = model.predict(X_test)

y_pred = pd.Series(
    y_pred_numeric,
    index=y_test.index
).map(GAS_NAMES)

if y_pred.isna().any():
    unknown_labels = pd.Series(y_pred_numeric).unique()
    raise ValueError(
        f"Unknown numeric labels predicted by model: {unknown_labels}"
    )

accuracy = accuracy_score(y_test, y_pred)
balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print(f"\nAccuracy: {accuracy:.4f}")
print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
print(f"Macro F1 Score: {macro_f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

test_df["predicted_gas"] = y_pred.values

test_df["correct_prediction"] = (
    test_df[TARGET_COLUMN] == test_df["predicted_gas"]
)


# ============================================================
# 4. CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 60)
print("2. CONFUSION MATRIX")
print("=" * 60)

class_labels = sorted(y_test.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_labels
)

print("\nClass order:")
print(class_labels)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_labels,
    yticklabels=class_labels
)

plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted Gas")
plt.ylabel("Actual Gas")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "logistic_confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nSaved logistic_confusion_matrix.png")


# ============================================================
# 5. PERFORMANCE ACROSS TEST BATCHES
# ============================================================

print("\n" + "=" * 60)
print("3. PERFORMANCE ACROSS BATCHES")
print("=" * 60)

batch_results = []

for batch_number in TEST_BATCHES:

    batch_data = test_df[
        test_df[BATCH_COLUMN] == batch_number
    ]

    batch_accuracy = accuracy_score(
        batch_data[TARGET_COLUMN],
        batch_data["predicted_gas"]
    )

    batch_results.append({
        "batch": batch_number,
        "measurements": len(batch_data),
        "accuracy": batch_accuracy
    })

batch_results_df = pd.DataFrame(batch_results)

print("\nBatch-wise performance:")
print(batch_results_df.to_string(index=False))

batch_results_df.to_csv(
    REPORT_DIR / "logistic_batch_performance.csv",
    index=False
)

plt.figure(figsize=(8, 5))

sns.barplot(
    data=batch_results_df,
    x="batch",
    y="accuracy"
)

plt.title("Logistic Regression Accuracy Across Test Batches")
plt.xlabel("Batch")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "logistic_batch_accuracy.png",
    dpi=300
)

plt.close()

print("\nSaved logistic_batch_accuracy.png")


# ============================================================
# 6. ERROR ANALYSIS BY CONCENTRATION
# ============================================================

print("\n" + "=" * 60)
print("4. ERROR ANALYSIS BY CONCENTRATION")
print("=" * 60)

concentration_analysis = (
    test_df.groupby("correct_prediction")["concentration_ppmv"]
    .agg(["count", "mean", "median", "min", "max"])
)

print("\nConcentration statistics:")
print(concentration_analysis)

concentration_analysis.to_csv(
    REPORT_DIR / "concentration_error_analysis.csv"
)

test_df["prediction_status"] = np.where(
    test_df["correct_prediction"],
    "Correct",
    "Incorrect"
)

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=test_df,
    x="prediction_status",
    y="concentration_ppmv"
)

plt.title("Prediction Errors Across Gas Concentrations")
plt.xlabel("Prediction Status")
plt.ylabel("Concentration (ppmv)")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "concentration_error_analysis.png",
    dpi=300
)

plt.close()

print("\nSaved concentration_error_analysis.png")


# ============================================================
# 7. PERFORMANCE BY GAS
# ============================================================

print("\n" + "=" * 60)
print("5. PERFORMANCE BY GAS")
print("=" * 60)

gas_results = (
    test_df.groupby(TARGET_COLUMN)
    .agg(
        measurements=("correct_prediction", "size"),
        accuracy=("correct_prediction", "mean"),
        mean_concentration=("concentration_ppmv", "mean")
    )
    .reset_index()
)

gas_results["accuracy"] *= 100

print("\nGas-wise performance:")
print(gas_results.to_string(index=False))

gas_results.to_csv(
    REPORT_DIR / "gas_wise_error_analysis.csv",
    index=False
)


# ============================================================
# 8. MISCLASSIFIED SAMPLES
# ============================================================

print("\n" + "=" * 60)
print("6. MISCLASSIFIED SAMPLES")
print("=" * 60)

misclassified = test_df[
    ~test_df["correct_prediction"]
].copy()

print("\nTotal incorrect predictions:", len(misclassified))
print("Total test measurements:", len(test_df))

error_rate = len(misclassified) / len(test_df)

print(f"Error rate: {error_rate:.4f}")

misclassified.to_csv(
    REPORT_DIR / "misclassified_samples.csv",
    index=False
)

print("\nSaved misclassified_samples.csv")


# ============================================================
# 9. MOST INFLUENTIAL SENSOR FEATURES
# ============================================================

print("\n" + "=" * 60)
print("7. MOST INFLUENTIAL SENSOR FEATURES")
print("=" * 60)

# Logistic Regression is stored inside a Pipeline.
# Find the estimator that contains the fitted coefficients.

classifier = None
classifier_name = None

if hasattr(model, "steps"):

    for step_name, step_model in model.steps:

        if hasattr(step_model, "coef_"):
            classifier = step_model
            classifier_name = step_name
            break

else:

    if hasattr(model, "coef_"):
        classifier = model
        classifier_name = type(model).__name__


if classifier is None:
    raise ValueError(
        "Could not find a fitted estimator with coef_. "
        "Please check the saved Logistic Regression model."
    )

print("\nClassifier found:", classifier_name)

# Calculate mean absolute coefficient across gas classes.
coefficients = np.abs(classifier.coef_).mean(axis=0)

if len(coefficients) != len(feature_columns):
    raise ValueError(
        f"Feature mismatch: {len(coefficients)} model coefficients "
        f"but {len(feature_columns)} dataset features. "
        "Check whether the pipeline transforms or selects features."
    )

importance_df = pd.DataFrame({
    "feature": feature_columns,
    "importance": coefficients
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 15 sensor features:")

print(
    importance_df.head(15).to_string(index=False)
)

importance_df.to_csv(
    REPORT_DIR / "logistic_feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance_df.head(15),
    x="importance",
    y="feature"
)

plt.title("Top 15 Logistic Regression Sensor Features")
plt.xlabel("Mean Absolute Coefficient")
plt.ylabel("Sensor Feature")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "logistic_feature_importance.png",
    dpi=300
)

plt.close()

print("\nSaved logistic_feature_importance.csv")
print("Saved logistic_feature_importance.png")


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("ERROR ANALYSIS COMPLETED!")
print("=" * 60)

print(f"\nOverall Accuracy: {accuracy:.4f}")
print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
print(f"Macro F1 Score: {macro_f1:.4f}")

print(f"Incorrect Predictions: {len(misclassified)}")
print(f"Total Test Measurements: {len(test_df)}")

print("\nAll reports saved in:")
print(REPORT_DIR)

print("\nGenerated reports:")
for file_path in sorted(REPORT_DIR.glob("*")):
    if file_path.is_file():
        print(" -", file_path.name)
