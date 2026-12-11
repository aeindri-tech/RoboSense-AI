
from pathlib import Path
import argparse

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "robosense_hybrid_pipeline.joblib"


def predict(input_path, output_path, model_path):
    print("Loading trained RoboSense AI pipeline...")

    bundle = joblib.load(model_path)

    classifier = bundle["classifier"]
    global_models = bundle["global_models"]
    gas_models = bundle["gas_models"]
    routing = bundle["routing"]
    gas_names = bundle["gas_names"]
    feature_columns = bundle["feature_columns"]

    print("Loading sensor measurements...")

    input_df = pd.read_csv(input_path)

    # Select only the sensor features used during training.
    missing = [
        column for column in feature_columns
        if column not in input_df.columns
    ]

    if missing:
        raise ValueError(
            f"Input is missing {len(missing)} required sensor features: "
            f"{missing[:10]}"
        )

    X = input_df[feature_columns].copy()

    if X.isnull().any().any():
        raise ValueError("Input contains missing sensor feature values.")

    print(f"Measurements: {len(X)}")
    print(f"Sensor features: {len(feature_columns)}")

    # 1. Predict gas identity.
    predicted_classes = classifier.predict(X).astype(int)

    predicted_gases = [
        gas_names[class_id]
        for class_id in predicted_classes
    ]

    # 2. Select the appropriate regressor for each prediction.
    concentration_predictions = []
    selected_models = []

    for position, gas in enumerate(predicted_gases):
        model_name = routing[gas]

        if model_name.startswith("Global"):
            selected_model = global_models[model_name]
        else:
            selected_model = gas_models[(model_name, gas)]

        sample = X.iloc[[position]]

        concentration = selected_model.predict(sample)[0]

        concentration_predictions.append(float(concentration))
        selected_models.append(model_name)

    # 3. Save results.
    results = pd.DataFrame({
        "predicted_gas": predicted_gases,
        "predicted_concentration_ppmv": concentration_predictions,
        "selected_regressor": selected_models,
    })

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_path, index=False)

    print("\nPREDICTION SUMMARY")
    print("=" * 55)
    print(results.head(10).to_string(index=False))

    print("\nPredicted gas distribution:")
    print(results["predicted_gas"].value_counts())

    print("\nAverage predicted concentration:")
    print(
        f"{results['predicted_concentration_ppmv'].mean():.2f} ppmv"
    )

    print(f"\nPredictions saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RoboSense AI gas classification and concentration prediction"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="CSV containing the 128 sensor features",
    )

    parser.add_argument(
        "--output",
        default=str(ROOT / "reports" / "predictions.csv"),
        help="Path for saving predictions",
    )

    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Path to the saved hybrid pipeline",
    )

    args = parser.parse_args()

    predict(args.input, args.output, args.model)
