
cat > README.md <<'EOF'
# RoboSense AI
### Gas Sensor Perception and Concentration Estimation for Mobile Robots

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Overview

RoboSense AI is a machine learning-based gas perception and concentration estimation system designed with mobile robotics applications in mind.

The project uses chemical gas sensor measurements to identify different gases and estimate their concentrations in parts per million by volume (ppmv).

It combines a gas classification model with a hybrid regression pipeline to provide an integrated prediction system. It also investigates how model performance varies across different data collection batches.

The project includes data preprocessing, exploratory data analysis, model training, evaluation, error analysis, an inference pipeline, and an interactive Streamlit dashboard.

## Objectives

- Identify different gases using chemical sensor measurements.
- Estimate gas concentration in ppmv.
- Compare multiple machine learning classification and regression algorithms.
- Investigate batch-dependent performance variation.
- Develop a hybrid classification and regression pipeline.
- Provide an interactive dashboard for predictions and model evaluation.
- Explore the potential application of machine learning in robotic gas perception.

## Dataset

The project uses the **Gas Sensor Array Drift Dataset at Different Concentrations** from the UCI Machine Learning Repository.

### Dataset Information

| Property | Description |
|---|---|
| Total measurements | 13,910 |
| Sensor features | 128 |
| Chemical sensors | 16 |
| Gas classes | 6 |
| Data collection batches | 10 |
| Time span | 36 months |
| Missing values | None in the cleaned dataset |
| Target variable | Concentration (ppmv) |

### Gas Classes

The dataset contains measurements for six gases:

1. Ethanol
2. Ethylene
3. Ammonia
4. Acetaldehyde
5. Acetone
6. Toluene

### Training and Evaluation Split

To investigate performance on later data collection batches, the dataset was divided chronologically by batch.

| Dataset | Batches | Measurements |
|---|---|---:|
| Training | 1–7 | 9,546 |
| Evaluation | 8–10 | 4,364 |

This split helps examine how models perform on measurements from later batches rather than relying only on a random train-test split.

**Evaluation note:** Batches 8–10 were used for evaluation and subsequent error analysis during project development. Therefore, these results should not be interpreted as a completely untouched independent benchmark.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computations |
| Pandas | Data processing and analysis |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning algorithms and evaluation |
| Joblib | Model serialization |
| Streamlit | Interactive dashboard |
| Git and GitHub | Version control |
| Git LFS | Storage of the trained pipeline |

## Project Workflow

The project follows an end-to-end machine learning workflow.

1. Dataset acquisition and preprocessing.
2. Exploratory data analysis.
3. Gas classification model development.
4. Concentration regression model development.
5. Gas-specific regression experiments.
6. Hybrid regression routing.
7. Model evaluation and error analysis.
8. Inference pipeline development.
9. Streamlit dashboard integration.

## Machine Learning Approach

### 1. Data Preprocessing

The original dataset was processed to create a structured dataset containing:

- 128 sensor-derived input features.
- Gas class and gas name.
- Gas concentration in ppmv.
- Batch identifier.

The metadata columns were separated from the sensor features before model training.

The resulting cleaned dataset contains 13,910 measurements and 132 columns.

### 2. Gas Classification

The classification task predicts the identity of a gas from its sensor measurements.

Multiple algorithms were explored, including:

- Logistic Regression
- Random Forest
- Support Vector Machine
- Extra Trees Classifier

Logistic Regression was selected as the final classification model based on the evaluated metrics.

**Final classifier: Logistic Regression**

| Metric | Score |
|---|---:|
| Accuracy | 73.05% |
| Macro F1-score | 0.7325 |
| Balanced Accuracy | 0.7312 |

The classifier predicts one of the six gas classes and its prediction is subsequently used by the hybrid regression pipeline.

### 3. Concentration Regression

The regression task estimates gas concentration in ppmv.

The following approaches were investigated:

- Ridge Regression
- Extra Trees Regression
- Gas-specific Ridge Regression
- Gas-specific Extra Trees Regression

The experiments showed that a single global model and individual gas-specific models have different strengths.

This motivated the development of a hybrid regression approach.

### 4. Hybrid Regression Pipeline

The final system combines gas classification with multiple regression models.

Instead of using one regression model for every gas, the pipeline selects a regressor based on the gas predicted by the classifier.

The routing strategy was selected using validation experiments on batch 7. The final pipeline was then trained using batches 1–7.

#### Selected Regression Routing

| Predicted Gas | Selected Regressor |
|---|---|
| Ethanol | Global Ridge Regression |
| Ethylene | Global Ridge Regression |
| Ammonia | Gas-specific Extra Trees Regression |
| Acetaldehyde | Gas-specific Ridge Regression |
| Acetone | Gas-specific Ridge Regression |
| Toluene | Gas-specific Ridge Regression |

This approach combines global and gas-specific regression models according to their observed performance.

The final pipeline performs two steps:

1. Predict the gas identity using the classification model.
2. Route the sensor measurement to the selected regression model to estimate concentration.

## Model Performance

### Regression Model Comparison

The final hybrid pipeline was evaluated against global regression baselines on batches 8–10.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Global Ridge Regression | 100.67 | 187.09 | 0.485 |
| Global Extra Trees | 103.35 | 177.68 | 0.535 |
| Hybrid Regression | 78.35 | 135.47 | 0.730 |

The hybrid model achieved:

- Approximately 22.2% lower MAE than Global Ridge Regression.
- Approximately 27.6% lower RMSE than Global Ridge Regression.
- An R² score of approximately 0.730.

MAE and RMSE are measured in ppmv.

### Batch-wise Performance

| Batch | Measurements | Hybrid MAE | Hybrid RMSE | Hybrid R² |
|---|---:|---:|---:|---:|
| Batch 8 | 294 | 27.23 | 45.22 | 0.379 |
| Batch 9 | 470 | 28.00 | 38.85 | 0.378 |
| Batch 10 | 3,600 | 89.09 | 147.93 | 0.713 |

The hybrid pipeline does not outperform every baseline on every individual batch. Global Extra Trees performs better on batches 8 and 9 in terms of MAE.

Batch 10 contains the majority of evaluation measurements and therefore has a substantial influence on the aggregate results.

These differences highlight the importance of evaluating machine learning models across multiple data collection batches.

## Visualizations and Analysis

The project includes visualizations and reports for understanding the dataset and evaluating model behavior.

Key analysis includes:

- Gas class distribution.
- Sensor feature exploration.
- Classification confusion matrix.
- Gas-wise classification performance.
- Regression model comparison.
- Batch-wise regression performance.
- Concentration prediction analysis.
- Routing error analysis.

The generated reports and visualizations are stored in the `reports/` directory.

## Streamlit Dashboard

RoboSense AI includes an interactive Streamlit dashboard for exploring the trained pipeline and its evaluation results.

### Dashboard Features

- Upload sensor measurement CSV files.
- Run gas classification and concentration estimation.
- View predicted gas identities.
- View estimated concentrations in ppmv.
- Explore gas distribution.
- Visualize concentration predictions.
- Download prediction results.
- Examine classification performance.
- Compare regression models.
- Analyze batch-wise performance.

### Running the Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## Getting Started

### Prerequisites

- Python 3.11 or compatible version.
- Git.
- Git LFS.

### 1. Clone the Repository

```bash
git clone https://github.com/aeindri-tech/RoboSense-AI.git
cd RoboSense-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows Git Bash:

```bash
source venv/Scripts/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download the Dataset

Run:

```bash
python src/download_data.py
```

This downloads and processes the dataset into the expected project data directory.

### 5. Run the Dashboard

```bash
streamlit run app.py
```

## Running Inference

The trained pipeline can be used to classify gases and estimate their concentrations from sensor measurements.

The input CSV must contain the expected 128 sensor feature columns. It should not contain the target or metadata columns.

Example:

```bash
python src/predict.py --input reports/demo_sensor_input.csv --output reports/demo_predictions.csv
```

The output CSV contains the prediction results, including:

- Predicted gas identity.
- Selected regression model.
- Estimated concentration in ppmv.

## Testing

The project includes automated tests for the prediction pipeline.

Run:

```bash
python -m pytest tests/ -v
```

The test suite checks:

- Pipeline structure.
- Valid gas classification outputs.
- Finite concentration predictions.
- Regression routing for all gas classes.
- Input feature schema consistency.

The current test suite contains five tests.

## Project Structure

```text
RoboSense-AI/
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- .gitattributes
|
|-- data/
|   |-- raw/
|       |-- gas_sensor_clean.csv
|
|-- models/
|   |-- robosense_hybrid_pipeline.joblib
|   |-- logistic_regression.joblib
|   |-- best_concentration_regressor.joblib
|   |-- other trained model artifacts
|
|-- reports/
|   |-- confusion_matrix.png
|   |-- gas_wise_error_analysis.csv
|   |-- final_hybrid_comparison.csv
|   |-- final_hybrid_batch_performance.csv
|   |-- final_hybrid_predictions.csv
|   |-- final_gas_classification_predictions.csv
|   |-- demo_predictions.csv
|
|-- src/
|   |-- download_data.py
|   |-- train_classifier.py
|   |-- train_regressor.py
|   |-- predict.py
|   |-- error_analysis.py
|   |-- analyze_routing_error.py
|
|-- tests/
    |-- test_pipeline.py
```

Note: The raw dataset is not included in the Git repository and should be downloaded using the provided script. Some experimental model and report files are also excluded from version control.

## Limitations

- This is an educational research prototype, not a certified gas detection or safety instrument.
- Predictions depend on the quality and distribution of input sensor measurements.
- The model has not been validated on a deployed mobile robot or live sensor platform.
- Batch-dependent performance variation does not, by itself, establish sensor drift.
- Classification errors can affect regression model selection.
- Reported evaluation results do not guarantee real-world performance.
- The evaluation batches were examined during development and should not be treated as a completely untouched benchmark.
- The dataset does not provide hazard labels, so the system does not make certified hazard or safety assessments.

## Future Improvements

- Evaluate the pipeline on additional gas sensor datasets.
- Improve gas classification performance, particularly for difficult-to-distinguish gases.
- Investigate domain adaptation and calibration techniques for batch-dependent variation.
- Explore time-series models for sequential sensor measurements.
- Integrate the inference pipeline with a mobile robot and live gas sensor hardware.
- Add real-time monitoring and visualization of sensor readings.
- Explore deployment using edge computing devices.

## References

1. UCI Machine Learning Repository. Gas Sensor Array Drift Dataset at Different Concentrations.

   https://doi.org/10.24432/C5RP6W

2. Scikit-learn documentation.

   https://scikit-learn.org/stable/

3. Pandas documentation.

   https://pandas.pydata.org/docs/

4. Streamlit documentation.

   https://docs.streamlit.io/

5. NumPy documentation.

   https://numpy.org/doc/

## Author

**Aeindri**

GitHub: https://github.com/aeindri-tech

---

This project was developed as an educational machine learning and robotics-oriented portfolio project.
