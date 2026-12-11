
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "gas_sensor_clean.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    feature_columns = [
        f"Feature{i}" for i in range(1, 129)
    ]

    # Separate sensor measurements and target labels.
    X = df[feature_columns]
    y = df["gas_class"]

    # Chronological batch-aware split.
    train_mask = df["batch"] <= 7
    test_mask = df["batch"] >= 8

    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    test_batches = df.loc[test_mask, "batch"]

    print("\nDATA SPLIT")
    print("Training measurements:", len(X_train))
    print("Testing measurements:", len(X_test))

    print("\nTraining gas distribution:")
    print(df.loc[train_mask, "gas_name"].value_counts())

    print("\nTesting gas distribution:")
    print(df.loc[test_mask, "gas_name"].value_counts())

    # First baseline model.
    print("\nTraining Random Forest...")

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    print("Training completed.")

    # Evaluate on future batches.
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )
    balanced_acc = balanced_accuracy_score(
        y_test,
        predictions
    )

    print("\n" + "=" * 50)
    print("CLASSIFICATION RESULTS")
    print("=" * 50)

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[1, 2, 3, 4, 5, 6],
            target_names=[
                "Ethanol",
                "Ethylene",
                "Ammonia",
                "Acetaldehyde",
                "Acetone",
                "Toluene"
            ],
            zero_division=0
        )
    )

    # Save confusion matrix.
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[1, 2, 3, 4, 5, 6]
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[
            "Ethanol",
            "Ethylene",
            "Ammonia",
            "Acetaldehyde",
            "Acetone",
            "Toluene"
        ],
        columns=[
            "Ethanol",
            "Ethylene",
            "Ammonia",
            "Acetaldehyde",
            "Acetone",
            "Toluene"
        ]
    )

    matrix_df.to_csv(
        REPORT_DIR / "confusion_matrix.csv"
    )

    # Evaluate performance separately on each future batch.
    batch_results = []

    for batch in sorted(test_batches.unique()):
        mask = test_batches == batch

        batch_accuracy = accuracy_score(
            y_test.loc[mask],
            predictions[mask]
        )

        batch_results.append({
            "batch": batch,
            "measurements": int(mask.sum()),
            "accuracy": batch_accuracy
        })

    batch_results_df = pd.DataFrame(batch_results)

    print("\nPERFORMANCE BY FUTURE BATCH")
    print(batch_results_df.to_string(index=False))

    batch_results_df.to_csv(
        REPORT_DIR / "batch_classification_results.csv",
        index=False
    )

    # Save trained model.
    model_path = MODEL_DIR / "random_forest_classifier.joblib"

    joblib.dump(model, model_path)

    print("\nModel saved to:", model_path)
    print("Confusion matrix saved.")
    print("Batch results saved.")

    print("\nBASELINE TRAINING COMPLETED!")


if __name__ == "__main__":
    main()
