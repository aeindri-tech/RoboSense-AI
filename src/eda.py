
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "gas_sensor_clean.csv"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def main():
    print("Loading RoboSense AI dataset...")

    df = pd.read_csv(DATA_PATH)

    feature_columns = [
        f"Feature{i}" for i in range(1, 129)
    ]

    print("\n" + "=" * 50)
    print("1. DATASET OVERVIEW")
    print("=" * 50)

    print("Shape:", df.shape)
    print("Measurements:", len(df))
    print("Features:", len(feature_columns))
    print("Gas classes:", df["gas_name"].nunique())
    print("Batches:", df["batch"].nunique())

    print("\nData types:")
    print(df.dtypes.value_counts())

    print("\nMissing values:", df.isnull().sum().sum())

    print("\nExact duplicate rows:", df.duplicated().sum())

    print("\n" + "=" * 50)
    print("2. GAS CLASS DISTRIBUTION")
    print("=" * 50)

    gas_counts = df["gas_name"].value_counts()

    print(gas_counts)

    plt.figure(figsize=(9, 5))
    sns.countplot(
        data=df,
        x="gas_name",
        order=gas_counts.index
    )

    plt.title("Distribution of Gas Classes")
    plt.xlabel("Gas")
    plt.ylabel("Number of Measurements")
    plt.xticks(rotation=25)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "gas_distribution.png",
        dpi=300
    )
    plt.close()

    print("\nSaved gas_distribution.png")

    print("\n" + "=" * 50)
    print("3. CONCENTRATION DISTRIBUTION")
    print("=" * 50)

    print(df["concentration_ppmv"].describe())

    plt.figure(figsize=(9, 5))
    sns.histplot(
        data=df,
        x="concentration_ppmv",
        bins=30,
        kde=True
    )

    plt.title("Gas Concentration Distribution")
    plt.xlabel("Concentration (ppmv)")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "concentration_distribution.png",
        dpi=300
    )
    plt.close()

    print("\nSaved concentration_distribution.png")

    print("\n" + "=" * 50)
    print("4. BATCH DISTRIBUTION")
    print("=" * 50)

    batch_counts = (
        df["batch"]
        .value_counts()
        .sort_index()
    )

    print(batch_counts)

    plt.figure(figsize=(9, 5))
    sns.barplot(
        x=batch_counts.index,
        y=batch_counts.values
    )

    plt.title("Measurements per Batch")
    plt.xlabel("Batch")
    plt.ylabel("Number of Measurements")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "batch_distribution.png",
        dpi=300
    )
    plt.close()

    print("\nSaved batch_distribution.png")

    print("\n" + "=" * 50)
    print("5. CONCENTRATION BY GAS")
    print("=" * 50)

    concentration_summary = (
        df.groupby("gas_name")["concentration_ppmv"]
        .agg(["count", "mean", "min", "max"])
        .round(2)
    )

    print(concentration_summary)

    plt.figure(figsize=(10, 5))
    sns.boxplot(
        data=df,
        x="gas_name",
        y="concentration_ppmv"
    )

    plt.title("Concentration Distribution by Gas")
    plt.xlabel("Gas")
    plt.ylabel("Concentration (ppmv)")
    plt.xticks(rotation=25)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "concentration_by_gas.png",
        dpi=300
    )
    plt.close()

    print("\nSaved concentration_by_gas.png")

    print("\n" + "=" * 50)
    print("6. SENSOR FEATURE STATISTICS")
    print("=" * 50)

    feature_stats = df[feature_columns].describe().T

    print(feature_stats.head(10))

    feature_stats.to_csv(
        REPORT_DIR / "feature_statistics.csv"
    )

    print("\nSaved feature_statistics.csv")

    print("\n" + "=" * 50)
    print("7. SENSOR FEATURE CORRELATION")
    print("=" * 50)

    # Visualize the first 20 features for readability.
    correlation = (
        df[feature_columns[:20]]
        .corr()
    )

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0
    )

    plt.title("Correlation Between First 20 Sensor Features")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "feature_correlation.png",
        dpi=300
    )
    plt.close()

    print("\nSaved feature_correlation.png")

    print("\n" + "=" * 50)
    print("8. GAS DISTRIBUTION ACROSS BATCHES")
    print("=" * 50)

    batch_gas_table = pd.crosstab(
        df["batch"],
        df["gas_name"]
    )

    print(batch_gas_table)

    batch_gas_table.to_csv(
        REPORT_DIR / "batch_gas_distribution.csv"
    )

    print("\nSaved batch_gas_distribution.csv")

    print("\nEDA COMPLETED SUCCESSFULLY!")
    print("All reports saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
