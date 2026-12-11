
from pathlib import Path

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
REPORTS.mkdir(exist_ok=True)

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


def make_models():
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


def evaluate(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def main():
    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    train = df[df["batch"] <= 6].copy()
    validation = df[df["batch"] == 7].copy()

    X_train = train.drop(columns=METADATA)
    y_train = train["concentration_ppmv"]

    X_val = validation.drop(columns=METADATA)
    y_val = validation["concentration_ppmv"].to_numpy()

    true_gases = validation["gas_name"].to_numpy()

    print(f"Training rows: {len(train)}")
    print(f"Validation rows: {len(validation)}")
    print(f"Features: {X_train.shape[1]}")

    # --------------------------------------------------
    # 1. TRAIN CLASSIFIER
    # --------------------------------------------------

    print("\nTraining Logistic Regression classifier...")

    classifier = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    classifier.fit(X_train, train["gas_class"])

    predicted_classes = classifier.predict(X_val).astype(int)

    predicted_gases = np.array([
        GAS_NAMES[class_id]
        for class_id in predicted_classes
    ])

    accuracy = accuracy_score(true_gases, predicted_gases)

    print(f"Validation classification accuracy: {accuracy:.4f}")

    # --------------------------------------------------
    # 2. TRAIN GLOBAL REGRESSORS
    # --------------------------------------------------

    print("\nTraining global regressors...")

    global_models = make_models()

    for model in global_models.values():
        model.fit(X_train, y_train)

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

    # --------------------------------------------------
    # 4. GENERATE FOUR CANDIDATE PREDICTIONS
    # --------------------------------------------------

    predictions = {
        name: model.predict(X_val)
        for name, model in global_models.items()
    }

    for model_name in ["Gas Ridge", "Gas Extra Trees"]:
        values = np.zeros(len(validation), dtype=float)

        for gas in GAS_NAMES.values():
            positions = np.flatnonzero(predicted_gases == gas)

            if len(positions):
                values[positions] = gas_models[
                    (model_name, gas)
                ].predict(X_val.iloc[positions])

        predictions[model_name] = values

    # --------------------------------------------------
    # 5. OVERALL VALIDATION COMPARISON
    # --------------------------------------------------

    rows = []

    for name, values in predictions.items():
        rows.append({
            "Model": name,
            **evaluate(y_val, values),
        })

    comparison = pd.DataFrame(rows).sort_values("MAE")

    print("\nVALIDATION MODEL COMPARISON")
    print(comparison.to_string(index=False))

    comparison.to_csv(
        REPORTS / "hybrid_validation_comparison.csv",
        index=False,
    )

    # --------------------------------------------------
    # 6. CHOOSE BEST MODEL FOR EACH PREDICTED GAS
    # --------------------------------------------------

    print("\nSELECTING MODEL BY PREDICTED GAS...")

    routing = {}
    routing_rows = []

    for gas in GAS_NAMES.values():
        positions = np.flatnonzero(predicted_gases == gas)

        if len(positions) == 0:
            continue

        actual_subset = y_val[positions]

        candidate_scores = {}

        for model_name, values in predictions.items():
            candidate_scores[model_name] = mean_absolute_error(
                actual_subset,
                values[positions],
            )

        best_model = min(candidate_scores, key=candidate_scores.get)
        routing[gas] = best_model

        for model_name, score in candidate_scores.items():
            routing_rows.append({
                "Predicted_Gas": gas,
                "Candidate_Model": model_name,
                "Measurements": len(positions),
                "MAE": score,
                "Selected": model_name == best_model,
            })

        print(
            f"{gas}: {best_model} "
            f"(validation MAE: {candidate_scores[best_model]:.3f})"
        )

    routing_df = pd.DataFrame(routing_rows)

    routing_df.to_csv(
        REPORTS / "hybrid_routing_selection.csv",
        index=False,
    )

    # --------------------------------------------------
    # 7. EVALUATE HYBRID PIPELINE
    # --------------------------------------------------

    hybrid_predictions = np.zeros(len(validation), dtype=float)

    for gas, model_name in routing.items():
        positions = np.flatnonzero(predicted_gases == gas)

        hybrid_predictions[positions] = predictions[model_name][positions]

    hybrid_metrics = evaluate(y_val, hybrid_predictions)

    print("\nHYBRID VALIDATION PERFORMANCE")
    print(hybrid_metrics)

    pd.DataFrame([hybrid_metrics]).to_csv(
        REPORTS / "hybrid_validation_metrics.csv",
        index=False,
    )

    # --------------------------------------------------
    # 8. SAVE VALIDATION PREDICTIONS
    # --------------------------------------------------

    output = pd.DataFrame({
        "actual_gas": true_gases,
        "predicted_gas": predicted_gases,
        "actual_concentration_ppmv": y_val,
        "hybrid_prediction_ppmv": hybrid_predictions,
        "batch": validation["batch"].to_numpy(),
    })

    for name, values in predictions.items():
        output[name] = values

    output.to_csv(
        REPORTS / "hybrid_validation_predictions.csv",
        index=False,
    )

    print("\nSaved validation reports in:", REPORTS)
    print("Hybrid validation experiment completed!")


if __name__ == "__main__":
    main()
