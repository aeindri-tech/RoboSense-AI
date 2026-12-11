
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "robosense_hybrid_pipeline.joblib"
DATA_PATH = ROOT / "data" / "raw" / "gas_sensor_clean.csv"


@pytest.fixture(scope="module")
def pipeline():
    assert MODEL_PATH.exists(), "Trained hybrid model not found."
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def sample_data(pipeline):
    assert DATA_PATH.exists(), "Clean dataset not found."

    data = pd.read_csv(DATA_PATH)

    feature_columns = pipeline["feature_columns"]

    X = data[feature_columns].head(5).copy()

    return X


def test_pipeline_structure(pipeline):

    assert "classifier" in pipeline
    assert "global_models" in pipeline
    assert "gas_models" in pipeline
    assert "routing" in pipeline
    assert "gas_names" in pipeline
    assert len(pipeline["feature_columns"]) == 128


def test_classifier_predicts_valid_gases(pipeline, sample_data):

    predictions = pipeline["classifier"].predict(sample_data)

    assert len(predictions) == len(sample_data)

    valid_classes = set(pipeline["gas_names"].keys())

    assert set(predictions).issubset(valid_classes)


def test_hybrid_regression_produces_finite_predictions(
    pipeline, sample_data
):

    predicted_classes = pipeline["classifier"].predict(sample_data)

    concentrations = []

    for i, predicted_class in enumerate(predicted_classes):

        gas = pipeline["gas_names"][int(predicted_class)]
        model_name = pipeline["routing"][gas]

        if model_name.startswith("Global"):
            model = pipeline["global_models"][model_name]
        else:
            model = pipeline["gas_models"][(model_name, gas)]

        prediction = model.predict(sample_data.iloc[[i]])[0]

        concentrations.append(float(prediction))

    assert len(concentrations) == len(sample_data)
    assert np.isfinite(concentrations).all()


def test_all_gases_have_routing(pipeline):

    for gas in pipeline["gas_names"].values():

        assert gas in pipeline["routing"]

        model_name = pipeline["routing"][gas]

        if model_name.startswith("Global"):
            assert model_name in pipeline["global_models"]
        else:
            assert (model_name, gas) in pipeline["gas_models"]


def test_input_feature_schema(pipeline, sample_data):

    assert list(sample_data.columns) == pipeline["feature_columns"]
    assert sample_data.shape[1] == 128
    assert not sample_data.isnull().any().any()
