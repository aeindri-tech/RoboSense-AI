
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
EXTRACT_DIR = RAW_DIR / "extracted"

RAW_DIR.mkdir(parents=True, exist_ok=True)
EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

URL = (
    "https://archive.ics.uci.edu/static/public/270/"
    "gas+sensor+array+drift+dataset+at+different+concentrations.zip"
)

ZIP_PATH = RAW_DIR / "gas_sensor_dataset.zip"

GAS_NAMES = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene",
}


def download_dataset():
    if not ZIP_PATH.exists():
        print("Downloading original UCI dataset...")
        urlretrieve(URL, ZIP_PATH)
    else:
        print("Dataset archive already downloaded.")

    print("Extracting batch files...")

    with ZipFile(ZIP_PATH, "r") as archive:
        archive.extractall(EXTRACT_DIR)


def parse_dataset():
    rows = []

    batch_files = sorted(EXTRACT_DIR.rglob("batch*.dat"))

    if not batch_files:
        raise FileNotFoundError(
            "No batch*.dat files found in the extracted dataset."
        )

    print(f"Found {len(batch_files)} batch files.")

    for file_path in batch_files:
        batch_number = int(file_path.stem.replace("batch", ""))

        print(f"Processing {file_path.name}...")

        with file_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                # First token: gas class;concentration
                label_parts = parts[0].split(";")

                if len(label_parts) != 2:
                    raise ValueError(
                        f"Invalid label in {file_path.name}, "
                        f"line {line_number}: {parts[0]}"
                    )

                gas_class = int(label_parts[0])
                concentration = float(label_parts[1])

                # Remaining tokens: feature_number:feature_value
                features = {}

                for token in parts[1:]:
                    feature_number, feature_value = token.split(":")
                    features[int(feature_number)] = float(feature_value)

                if len(features) != 128:
                    raise ValueError(
                        f"Expected 128 features, found {len(features)} "
                        f"in {file_path.name}, line {line_number}"
                    )

                if set(features.keys()) != set(range(1, 129)):
                    raise ValueError(
                        f"Invalid feature indices in {file_path.name}, "
                        f"line {line_number}"
                    )

                row = {
                    f"Feature{i}": features[i]
                    for i in range(1, 129)
                }

                row["gas_class"] = gas_class
                row["gas_name"] = GAS_NAMES[gas_class]
                row["concentration_ppmv"] = concentration
                row["batch"] = batch_number

                rows.append(row)

    return pd.DataFrame(rows)


def main():
    download_dataset()

    print("\nParsing dataset...")
    df = parse_dataset()

    output_path = RAW_DIR / "gas_sensor_clean.csv"
    df.to_csv(output_path, index=False)

    feature_columns = [
        f"Feature{i}" for i in range(1, 129)
    ]

    print("\n" + "=" * 45)
    print("DATASET VALIDATION")
    print("=" * 45)

    print("Dataset shape:", df.shape)
    print("Number of measurements:", len(df))
    print("Number of sensor features:", len(feature_columns))
    print("Missing values:", df.isnull().sum().sum())

    print("\nGas distribution:")
    print(df["gas_name"].value_counts())

    print("\nBatch distribution:")
    print(df["batch"].value_counts().sort_index())

    print("\nConcentration summary:")
    print(df["concentration_ppmv"].describe())

    print("\nFirst five rows:")
    print(df.head())

    print("\nSaved cleaned dataset to:")
    print(output_path)


if __name__ == "__main__":
    main()
