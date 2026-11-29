# FreshBakes Anomaly Detection Dashboard

## Project Overview
This project detects unusual sales patterns in bakery sales data using the **Isolation Forest** machine learning algorithm.

It includes a Streamlit dashboard that displays detected anomalies, anomaly scores, and daily sales trends with highlighted anomaly dates.

## Objectives
- Prepare daily sales features for each bakery item.
- Train an Isolation Forest model.
- Evaluate the model using a chronological training and validation split.
- Identify unusual sales records.
- Visualize anomalies through an interactive Streamlit dashboard.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Project Structure

```text
FreshBakes_Anomaly_Detection/
│
├── data/
│   ├── cleaned_bakery_sales.csv
│   ├── daily_item_features.csv
│   └── validation_anomalies.csv
│
├── models/
│   └── isolation_forest_pipeline.joblib
│
├── notebooks/
│   ├── 01_anomaly_detection.py
│   ├── 02_prepare_features.py
│   └── 03_train_model.py
│
├── app.py
└── README.md
```

## Methodology

### 1. Data Preparation
The cleaned bakery sales dataset was grouped by date and bakery item.

The following features were created:
- Total quantity
- Total sales
- Average price
- Transaction count
- Day of the week
- Month

### 2. Model Training
An Isolation Forest model was trained using:
- 200 estimators
- 3% contamination setting
- Random state of 42

The data was divided chronologically:
- Training records: 22,999
- Validation records: 6,203

### 3. Model Evaluation
The model detected 225 anomalous records in the validation dataset, representing an anomaly rate of 3.63%.

This is an unsupervised anomaly detection project, so the detected anomalies are not confirmed fraud or errors. The anomaly score indicates how unusual a record is; it is not a probability or confidence percentage.

## Dashboard Features
- Total validation records
- Number of detected anomalies
- Anomaly percentage
- Table of anomalous bakery sales records
- Anomaly scores
- Daily sales time-series chart
- Red markers for dates containing anomalous bakery items

## How to Run the Project

### 1. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib streamlit joblib
```

### 2. Train the model

```bash
python notebooks/03_train_model.py
```

### 3. Launch the dashboard

```bash
streamlit run app.py
```

## Results
The Isolation Forest model successfully identified unusual bakery sales records and the Streamlit dashboard visualizes these records alongside daily sales trends.

## Author
Developed as part of the Ezitech internship project.