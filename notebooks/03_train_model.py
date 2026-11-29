
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

# 1. Load the cleaned bakery dataset
df = pd.read_csv("data/cleaned_bakery_sales.csv")

df["date"] = pd.to_datetime(df["date"])

print("Cleaned dataset loaded successfully!")

# 2. Prepare daily sales features for each bakery item
daily_item = df.groupby(["date", "article"]).agg(
    total_quantity=("Quantity", "sum"),
    total_sales=("sales", "sum"),
    average_price=("unit_price", "mean"),
    transaction_count=("ticket_number", "nunique")
).reset_index()

daily_item["day_of_week"] = daily_item["date"].dt.day_of_week
daily_item["month"] = daily_item["date"].dt.month

# Save the prepared feature dataset
daily_item.to_csv("data/daily_item_features.csv", index=False)

print("Features prepared successfully!")
print("Feature dataset shape:", daily_item.shape)

# 3. Select features for the model
numeric_features = [
    "total_quantity",
    "total_sales",
    "average_price",
    "transaction_count",
    "day_of_week",
    "month"
]

categorical_features = ["article"]

X = daily_item[numeric_features + categorical_features]

# 4. Split data by date (80% training, 20% validation)
daily_item = daily_item.sort_values("date")

split_index = int(daily_item["date"].nunique() * 0.8)
split_date = sorted(daily_item["date"].unique())[split_index]

train_data = daily_item[daily_item["date"] < split_date]
validation_data = daily_item[daily_item["date"] >= split_date]

X_train = train_data[numeric_features + categorical_features]
X_validation = validation_data[numeric_features + categorical_features]

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_validation))

# 5. Prepare the data for machine learning
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        ("category", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# 6. Create the Isolation Forest model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("isolation_forest", IsolationForest(
        n_estimators=200,
        contamination=0.03,
        random_state=42,
        n_jobs=-1
    ))
])

# 7. Train the model
model.fit(X_train)

print("\nIsolation Forest model trained successfully!")

# 8. Evaluate on the validation data
predictions = model.predict(X_validation)

# Higher scores indicate more unusual records
anomaly_scores = -model.decision_function(X_validation)

validation_results = validation_data.copy()
validation_results["prediction"] = predictions
validation_results["anomaly_score"] = anomaly_scores
validation_results["status"] = validation_results["prediction"].map({
    -1: "Anomaly",
    1: "Normal"
})

anomalies = validation_results[
    validation_results["status"] == "Anomaly"
]

print("\nValidation Results:")
print("Total validation records:", len(validation_results))
print("Detected anomalies:", len(anomalies))
print(
    "Anomaly percentage:",
    round(len(anomalies) / len(validation_results) * 100, 2),
    "%"
)

print("\nTop 10 unusual records:")
print(
    anomalies.sort_values(
        "anomaly_score", ascending=False
    )[["date", "article", "total_sales", "anomaly_score"]].head(10)
)

# 9. Save validation results and trained model
validation_results.to_csv(
    "data/validation_anomalies.csv", index=False
)

joblib.dump(
    model, "models/isolation_forest_pipeline.joblib"
)

print("\nModel saved successfully!")
print("Validation results saved successfully!")
