
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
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

    X = df[feature_columns]
    y = df["gas_class"]

    train_mask = df["batch"] <= 7
    test_mask = df["batch"] >= 8

    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    test_batches = df.loc[test_mask, "batch"]

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "RBF SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                class_weight="balanced"
            ))
        ])
    }

    results = []
    batch_results = []

    for name, model in models.items():

        print("\n" + "=" * 50)
        print("Training:", name)
        print("=" * 50)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test, predictions
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro"
        )

        balanced_acc = balanced_accuracy_score(
            y_test,
            predictions
        )

        results.append({
            "model": name,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "balanced_accuracy": balanced_acc
        })

        print(f"Accuracy:          {accuracy:.4f}")
        print(f"Macro F1:          {macro_f1:.4f}")
        print(f"Balanced Accuracy: {balanced_acc:.4f}")

        for batch in sorted(test_batches.unique()):

            mask = test_batches == batch

            batch_accuracy = accuracy_score(
                y_test.loc[mask],
                predictions[mask]
            )

            batch_results.append({
                "model": name,
                "batch": batch,
                "accuracy": batch_accuracy
            })

            print(
                f"Batch {batch} accuracy: "
                f"{batch_accuracy:.4f}"
            )

        # Save each trained model.
        filename = (
            name.lower()
            .replace(" ", "_")
            .replace("-", "_")
            + ".joblib"
        )

        joblib.dump(
            model,
            MODEL_DIR / filename
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="macro_f1",
        ascending=False
    )

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    print(results_df.to_string(index=False))

    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    batch_df = pd.DataFrame(batch_results)

    batch_df.to_csv(
        REPORT_DIR / "model_batch_comparison.csv",
        index=False
    )

    print("\nSaved model comparison reports.")
    print("Saved trained models.")
    print("\nMODEL COMPARISON COMPLETED!")


if __name__ == "__main__":
    main()
