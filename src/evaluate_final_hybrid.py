
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "raw" / "gas_sensor_clean.csv"
REPORTS = ROOT / "reports"
MODELS_DIR = ROOT / "models"

REPORTS.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

METADATA = [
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

# Frozen using the batch-7 validation experiment.
ROUTING = {
    "Ethanol": "Global Ridge",
    "Ethylene": "Global Ridge",
    "Ammonia": "Gas Extra Trees",
    "Acetaldehyde": "Gas Ridge",
    "Acetone": "Gas Ridge",
    "Toluene": "Gas Ridge",
}


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def make_global_models():
    return {
        "Global Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=1.0)),
        ]),
        "Global Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }


def make_gas_models():
    models = {}

    for gas in GAS_NAMES.values():
        models[("Gas Ridge", gas)] = Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=1.0)),
        ])

        models[("Gas Extra Trees", gas)] = ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )

    return models


def main():
    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    train = df[df["batch"] <= 7].copy()
    test = df[df["batch"] >= 8].copy()

    X_train = train.drop(columns=METADATA)
    y_train = train["concentration_ppmv"]

    X_test = test.drop(columns=METADATA)
    y_test = test["concentration_ppmv"].to_numpy()

    true_gases = test["gas_name"].to_numpy()

    print(f"Training measurements: {len(train)}")
    print(f"Final test measurements: {len(test)}")
    print(f"Sensor features: {X_train.shape[1]}")

    # --------------------------------------------------
    # 1. TRAIN CLASSIFIER ON BATCHES 1-7
    # --------------------------------------------------

    print("\nTraining final gas classifier...")

    classifier = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    classifier.fit(X_train, train["gas_class"])

    predicted_classes = classifier.predict(X_test).astype(int)

    predicted_gases = np.array([
        GAS_NAMES[class_id]
        for class_id in predicted_classes
    ])

    classifier_accuracy = accuracy_score(
        true_gases,
        predicted_gases,
    )

    print(f"Final test classifier accuracy: {classifier_accuracy:.4f}")

    # --------------------------------------------------
    # 2. TRAIN GLOBAL REGRESSORS
    # --------------------------------------------------

    print("\nTraining global regressors...")

    global_models = make_global_models()

    for name, model in global_models.items():
        model.fit(X_train, y_train)
        print(f"Trained: {name}")

    # --------------------------------------------------
    # 3. TRAIN GAS-SPECIFIC REGRESSORS
    # --------------------------------------------------

    print("\nTraining gas-specific regressors...")

    gas_models = make_gas_models()

    for gas in GAS_NAMES.values():
        gas_train = train[train["gas_name"] == gas]

        X_gas = gas_train.drop(columns=METADATA)
        y_gas = gas_train["concentration_ppmv"]

        for model_name in ["Gas Ridge", "Gas Extra Trees"]:
            gas_models[(model_name, gas)].fit(X_gas, y_gas)

        print(f"Trained gas-specific models: {gas}")

    # --------------------------------------------------
    # 4. GLOBAL MODEL PREDICTIONS
    # --------------------------------------------------

    predictions = {}

    for name, model in global_models.items():
        predictions[name] = model.predict(X_test)

    # --------------------------------------------------
    # 5. FROZEN HYBRID ROUTING
    # --------------------------------------------------

    print("\nApplying frozen hybrid routing...")

    hybrid_predictions = np.zeros(len(test), dtype=float)

    for gas, model_name in ROUTING.items():
        positions = np.flatnonzero(predicted_gases == gas)

        if len(positions) == 0:
            continue

        if model_name.startswith("Global"):
            selected_model = global_models[model_name]
        else:
            selected_model = gas_models[(model_name, gas)]

        hybrid_predictions[positions] = selected_model.predict(
            X_test.iloc[positions]
        )

        print(
            f"{gas}: {model_name} "
            f"({len(positions)} measurements)"
        )

    predictions["Hybrid"] = hybrid_predictions

    # --------------------------------------------------
    # 6. OVERALL FINAL TEST COMPARISON
    # --------------------------------------------------

    rows = []

    for name, values in predictions.items():
        rows.append({
            "Model": name,
            "Measurements": len(test),
            **calculate_metrics(y_test, values),
        })

    comparison = pd.DataFrame(rows).sort_values("MAE")

    print("\nFINAL HELD-OUT TEST COMPARISON")
    print("=" * 75)
    print(comparison.to_string(index=False))

    comparison.to_csv(
        REPORTS / "final_hybrid_comparison.csv",
        index=False,
    )

    # --------------------------------------------------
    # 7. BATCH-WISE PERFORMANCE
    # --------------------------------------------------

    batch_rows = []

    test_batches = test["batch"].to_numpy()

    for batch in sorted(np.unique(test_batches)):
        mask = test_batches == batch

        for name, values in predictions.items():
            batch_rows.append({
                "Batch": batch,
                "Model": name,
                "Measurements": int(mask.sum()),
                **calculate_metrics(
                    y_test[mask],
                    values[mask],
                ),
            })

    batch_df = pd.DataFrame(batch_rows)

    batch_df.to_csv(
        REPORTS / "final_hybrid_batch_performance.csv",
        index=False,
    )

    print("\nBATCH-WISE FINAL TEST PERFORMANCE")
    print("=" * 75)
    print(batch_df.to_string(index=False))

    # --------------------------------------------------
    # 8. GAS CLASSIFICATION REPORT
    # --------------------------------------------------

    gas_accuracy = pd.DataFrame({
        "Actual_Gas": true_gases,
        "Predicted_Gas": predicted_gases,
    })

    gas_accuracy.to_csv(
        REPORTS / "final_gas_classification_predictions.csv",
        index=False,
    )

    # --------------------------------------------------
    # 9. SAVE SAMPLE-LEVEL PREDICTIONS
    # --------------------------------------------------

    output = pd.DataFrame({
        "actual_gas": true_gases,
        "predicted_gas": predicted_gases,
        "actual_concentration_ppmv": y_test,
        "batch": test_batches,
    })

    for name, values in predictions.items():
        output[name] = values

    output.to_csv(
        REPORTS / "final_hybrid_predictions.csv",
        index=False,
    )

    # --------------------------------------------------
    # 10. SAVE FINAL PIPELINE
    # --------------------------------------------------

    pipeline_bundle = {
        "classifier": classifier,
        "global_models": global_models,
        "gas_models": gas_models,
        "routing": ROUTING,
        "gas_names": GAS_NAMES,
        "feature_columns": list(X_train.columns),
    }

    pipeline_path = MODELS_DIR / "robosense_hybrid_pipeline.joblib"

    joblib.dump(pipeline_bundle, pipeline_path)

    print("\nSaved final pipeline:")
    print(pipeline_path)

    print("\nSaved reports:")
    print("reports/final_hybrid_comparison.csv")
    print("reports/final_hybrid_batch_performance.csv")
    print("reports/final_hybrid_predictions.csv")
    print("reports/final_gas_classification_predictions.csv")

    print("\nFinal held-out evaluation completed!")


if __name__ == "__main__":
    main()
