
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "raw" / "gas_sensor_clean.csv"
CLASSIFIER_PATH = ROOT / "models" / "logistic_regression.joblib"
GAS_MODELS_PATH = ROOT / "models" / "gas_specific_regressors.joblib"

GLOBAL_MODELS = {
    "Ridge Regression": ROOT / "models" / "ridge_regression_regressor.joblib",
    "Extra Trees": ROOT / "models" / "extra_trees_regressor.joblib",
}

REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

METADATA_COLUMNS = [
    "gas_class",
    "gas_name",
    "concentration_ppmv",
    "batch",
]

GAS_NAMES = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene",
}


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


# --------------------------------------------------
# GAS-SPECIFIC PREDICTION
# --------------------------------------------------

def predict_with_gas_models(X, gas_labels, gas_models, model_name):
    """
    Select a gas-specific regressor for each sample.

    gas_labels can contain either:
    - Actual gas names (oracle evaluation)
    - Classifier-predicted gas names (realistic pipeline)
    """

    predictions = np.zeros(len(X), dtype=float)

    for gas_name in GAS_NAMES.values():
        positions = np.flatnonzero(gas_labels == gas_name)

        if len(positions) == 0:
            continue

        model_key = (model_name, gas_name)

        if model_key not in gas_models:
            raise KeyError(f"Missing model: {model_key}")

        selected_model = gas_models[model_key]
        predictions[positions] = selected_model.predict(
            X.iloc[positions]
        )

    return predictions


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    print("\nLoading dataset and trained models...")

    df = pd.read_csv(DATA_PATH)

    classifier = joblib.load(CLASSIFIER_PATH)
    gas_models = joblib.load(GAS_MODELS_PATH)

    global_models = {
        name: joblib.load(path)
        for name, path in GLOBAL_MODELS.items()
    }

    # Same chronological split used in previous experiments.
    train_df = df[df["batch"] <= 7].copy()
    test_df = df[df["batch"] >= 8].copy()

    X_test = test_df.drop(columns=METADATA_COLUMNS)
    y_test = test_df["concentration_ppmv"].to_numpy()

    true_gases = test_df["gas_name"].to_numpy()

    print(f"Training measurements: {len(train_df)}")
    print(f"Testing measurements: {len(test_df)}")
    print(f"Sensor features: {X_test.shape[1]}")

    # --------------------------------------------------
    # CLASSIFIER PREDICTIONS
    # --------------------------------------------------

    print("\nRunning gas classifier...")

    predicted_classes = classifier.predict(X_test).astype(int)

    predicted_gases = np.array([
        GAS_NAMES[class_id]
        for class_id in predicted_classes
    ])

    classifier_accuracy = np.mean(predicted_gases == true_gases)

    print(f"Classifier accuracy: {classifier_accuracy:.4f}")

    # --------------------------------------------------
    # EVALUATE REGRESSION APPROACHES
    # --------------------------------------------------

    all_predictions = {}
    metric_rows = []

    for model_name in ["Ridge Regression", "Extra Trees"]:
        print(f"\nEvaluating {model_name}...")

        # 1. Global model: no gas-specific routing.
        global_predictions = global_models[model_name].predict(X_test)

        # 2. Oracle: route using the actual gas identity.
        oracle_predictions = predict_with_gas_models(
            X_test,
            true_gases,
            gas_models,
            model_name,
        )

        # 3. Realistic cascade: route using classifier predictions.
        cascade_predictions = predict_with_gas_models(
            X_test,
            predicted_gases,
            gas_models,
            model_name,
        )

        predictions_for_model = {
            f"Global {model_name}": global_predictions,
            f"Gas-specific {model_name} (true gas)": oracle_predictions,
            f"Gas-specific {model_name} (predicted gas)": cascade_predictions,
        }

        for approach, predictions in predictions_for_model.items():
            all_predictions[approach] = predictions

            metrics = calculate_metrics(y_test, predictions)

            metric_rows.append({
                "Approach": approach,
                "Measurements": len(y_test),
                **metrics,
            })

            print(
                f"{approach}\n"
                f"  MAE:  {metrics['MAE']:.4f} ppmv\n"
                f"  RMSE: {metrics['RMSE']:.4f} ppmv\n"
                f"  R2:   {metrics['R2']:.4f}"
            )

    # --------------------------------------------------
    # SAVE OVERALL METRICS
    # --------------------------------------------------

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df = metrics_df.sort_values("MAE")

    metrics_path = REPORTS_DIR / "pipeline_model_comparison.csv"
    metrics_df.to_csv(metrics_path, index=False)

    print("\nOVERALL PIPELINE COMPARISON")
    print("=" * 75)
    print(metrics_df.to_string(index=False))

    # --------------------------------------------------
    # SAVE SAMPLE-LEVEL PREDICTIONS
    # --------------------------------------------------

    prediction_df = pd.DataFrame({
        "actual_gas": true_gases,
        "predicted_gas": predicted_gases,
        "actual_concentration_ppmv": y_test,
        "batch": test_df["batch"].to_numpy(),
    })

    for approach, predictions in all_predictions.items():
        prediction_df[approach] = predictions

    prediction_path = REPORTS_DIR / "pipeline_predictions.csv"
    prediction_df.to_csv(prediction_path, index=False)

    # --------------------------------------------------
    # BATCH-WISE PERFORMANCE
    # --------------------------------------------------

    batch_rows = []

    for batch in sorted(test_df["batch"].unique()):
        mask = test_df["batch"].to_numpy() == batch

        for approach, predictions in all_predictions.items():
            metrics = calculate_metrics(
                y_test[mask],
                predictions[mask],
            )

            batch_rows.append({
                "Batch": batch,
                "Approach": approach,
                "Measurements": int(mask.sum()),
                **metrics,
            })

    batch_df = pd.DataFrame(batch_rows)

    batch_path = REPORTS_DIR / "pipeline_batch_performance.csv"
    batch_df.to_csv(batch_path, index=False)

    print("\nBATCH-WISE PERFORMANCE")
    print("=" * 75)
    print(batch_df.to_string(index=False))

    print("\nSaved reports:")
    print(metrics_path)
    print(prediction_path)
    print(batch_path)

    print("\nPipeline evaluation completed successfully!")


if __name__ == "__main__":
    main()
