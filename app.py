from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "robosense_hybrid_pipeline.joblib"
DATA_PATH = ROOT / "data" / "raw" / "gas_sensor_clean.csv"

st.set_page_config(
    page_title="RoboSense AI",
    page_icon="🤖",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def predict_sensor_data(data, pipeline):

    feature_columns = pipeline["feature_columns"]
    missing = [col for col in feature_columns if col not in data.columns]

    if missing:
        raise ValueError(
            f"Missing {len(missing)} required sensor features: "
            f"{missing[:10]}"
        )

    X = data[feature_columns].copy()

    for col in feature_columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    if X.isnull().any().any():
        raise ValueError("Input contains missing or non-numeric sensor values.")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Input contains infinite values.")

    predicted_classes = pipeline["classifier"].predict(X)

    gas_names = pipeline["gas_names"]

    predicted_gases = [
        gas_names[int(label)]
        for label in predicted_classes
    ]

    concentrations = []
    selected_models = []

    for i, gas in enumerate(predicted_gases):

        model_name = pipeline["routing"][gas]

        if model_name.startswith("Global"):
            model = pipeline["global_models"][model_name]
        else:
            model = pipeline["gas_models"][(model_name, gas)]

        prediction = model.predict(X.iloc[[i]])[0]

        concentrations.append(float(prediction))
        selected_models.append(model_name)

    results = data.copy()

    results["predicted_gas"] = predicted_gases
    results["predicted_concentration_ppmv"] = concentrations
    results["selected_regressor"] = selected_models

    return results


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🤖 RoboSense AI")
st.subheader("Gas Sensor Perception and Concentration Estimation")

st.markdown(
    """
    An ML-based perception system designed to process
    electronic nose sensor measurements, classify gas identities,
    and estimate gas concentrations.
    """
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("About the Project")

st.sidebar.markdown(
    """
    **RoboSense AI**

    - 128 sensor features
    - 6 gas classes
    - Logistic Regression classifier
    - Hybrid concentration regression
    - Batch-aware evaluation
    """
)

st.sidebar.caption(
    "Educational research prototype. Predictions are not "
    "certified gas safety measurements."
)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

try:
    pipeline = load_pipeline()
except Exception as error:
    st.error(f"Could not load trained model: {error}")
    st.stop()


# --------------------------------------------------
# INPUT
# --------------------------------------------------

st.header("Sensor Data Input")

st.write(
    "Upload a CSV containing the 128 sensor features. "
    "Gas labels and concentration values are not required."
)

# Preserve sensor data across Streamlit reruns
if "sensor_data" not in st.session_state:
    st.session_state.sensor_data = None

uploaded_file = st.file_uploader(
    "Upload sensor measurements",
    type=["csv"]
)

use_demo = st.button("Use 5 demo sensor measurements")

# Handle uploaded CSV
if uploaded_file is not None:
    try:
        st.session_state.sensor_data = pd.read_csv(uploaded_file)
    except Exception as error:
        st.error(f"Could not read CSV: {error}")
        st.stop()

# Handle demo data
elif use_demo:
    try:
        raw_data = pd.read_csv(DATA_PATH)

        metadata = [
            "gas_class",
            "gas_name",
            "concentration_ppmv",
            "batch"
        ]

        st.session_state.sensor_data = (
            raw_data.drop(columns=metadata).head(5)
        )

        st.info(
            "Demo readings are taken from the original dataset. "
            "They demonstrate inference, not independent validation."
        )

    except Exception as error:
        st.error(f"Could not load demo data: {error}")
        st.stop()

# Retrieve persistent data
data = st.session_state.sensor_data

# Display input and prediction controls
if data is not None:

    st.write(f"**Measurements uploaded:** {len(data)}")

    with st.expander("Preview input data"):
        st.dataframe(data.head(10), use_container_width=True)

    if st.button("Run RoboSense AI", type="primary"):

        try:
            with st.spinner("Processing sensor measurements..."):

                if len(data) == 0:
                    raise ValueError("No sensor measurements found.")

                if len(data) > 10000:
                    raise ValueError(
                        "Please upload at most 10,000 measurements."
                    )

                results = predict_sensor_data(data, pipeline)

            st.success("Predictions generated successfully!")

            st.divider()
            st.header("Prediction Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Measurements",
                len(results)
            )

            col2.metric(
                "Predicted Gas Types",
                results["predicted_gas"].nunique()
            )

            col3.metric(
                "Average Estimated Concentration",
                f"{results['predicted_concentration_ppmv'].mean():.2f} ppmv"
            )

            st.subheader("Gas Classification Distribution")

            gas_counts = results["predicted_gas"].value_counts()
            st.bar_chart(gas_counts)

            st.subheader("Estimated Concentrations")

            st.bar_chart(
                results["predicted_concentration_ppmv"]
            )

            st.subheader("Detailed Predictions")

            st.dataframe(
                results[
                    [
                        "predicted_gas",
                        "predicted_concentration_ppmv",
                        "selected_regressor"
                    ]
                ],
                use_container_width=True
            )

            csv = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Predictions CSV",
                data=csv,
                file_name="robosense_predictions.csv",
                mime="text/csv"
            )

            st.caption(
                "Concentration estimates are model outputs and "
                "should not be used for safety-critical decisions."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")



# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

st.divider()

st.header("🔬 Model Evaluation")

st.write(
    "Explore the performance of the classification model "
    "and the final hybrid concentration estimation pipeline."
)

reports_dir = ROOT / "reports"

# Evaluation tabs
tab1, tab2, tab3 = st.tabs([
    "Classification",
    "Regression",
    "Batch Analysis"
])


# --------------------------------------------------
# TAB 1: CLASSIFICATION
# --------------------------------------------------

with tab1:

    st.subheader("Gas Classification Performance")

    st.metric("Test Accuracy", "73.05%")
    st.metric("Macro F1 Score", "0.733")

    confusion_path = reports_dir / "logistic_confusion_matrix.png"

    if confusion_path.exists():
        st.write("**Confusion Matrix**")
        st.image(
            str(confusion_path),
            caption="Logistic Regression confusion matrix",
            use_container_width=True
        )
    else:
        st.warning("Confusion matrix image not found.")

    gas_report = reports_dir / "gas_wise_error_analysis.csv"

    if gas_report.exists():
        st.subheader("Gas-wise Classification Analysis")
        gas_df = pd.read_csv(gas_report)
        st.dataframe(gas_df, use_container_width=True)
    else:
        st.info("Gas-wise classification report not found.")


# --------------------------------------------------
# TAB 2: REGRESSION
# --------------------------------------------------

with tab2:

    st.subheader("Hybrid Regression Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", "78.35 ppmv")
    col2.metric("RMSE", "135.47 ppmv")
    col3.metric("R² Score", "0.730")

    comparison_path = reports_dir / "final_hybrid_comparison.csv"

    if comparison_path.exists():
        st.subheader("Model Comparison")

        comparison_df = pd.read_csv(comparison_path)

        st.dataframe(
            comparison_df,
            use_container_width=True
        )
    else:
        st.warning("Final hybrid comparison report not found.")

    st.caption(
        "The hybrid pipeline combines global and gas-specific "
        "regression models using a frozen routing strategy."
    )


# --------------------------------------------------
# TAB 3: BATCH ANALYSIS
# --------------------------------------------------

with tab3:

    st.subheader("Performance Across Test Batches")

    batch_path = reports_dir / "final_hybrid_batch_performance.csv"

    if batch_path.exists():

        batch_df = pd.read_csv(batch_path)

        st.write(
            "The following report compares model performance "
            "across batches 8, 9 and 10."
        )

        st.dataframe(
            batch_df,
            use_container_width=True
        )

    else:
        st.warning("Batch performance report not found.")

    st.info(
        "Batch-wise performance can vary because the sensor "
        "measurements come from different collection batches. "
        "This variation alone does not establish sensor drift."
    )

    predictions_path = reports_dir / "final_hybrid_predictions.csv"

    if predictions_path.exists():

        with st.expander("Explore individual test predictions"):

            predictions_df = pd.read_csv(predictions_path)

            st.dataframe(
                predictions_df.head(100),
                use_container_width=True
            )

            st.download_button(
                "Download evaluation predictions",
                data=predictions_df.to_csv(index=False).encode("utf-8"),
                file_name="robosense_evaluation_predictions.csv",
                mime="text/csv"
            )

