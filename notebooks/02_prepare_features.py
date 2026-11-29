
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/cleaned_bakery_sales.csv")

# Convert date into datetime format
df["date"] = pd.to_datetime(df["date"])

# Group sales by date and bakery item
daily_item = df.groupby(
    ["date", "article"]
).agg(
    total_quantity=("Quantity", "sum"),
    total_sales=("sales", "sum"),
    average_price=("unit_price", "mean"),
    transaction_count=("ticket_number", "nunique")
).reset_index()

# Extract date-related features
daily_item["day_of_week"] = daily_item["date"].dt.day_of_week
daily_item["month"] = daily_item["date"].dt.month

# Display results
print("Daily item data prepared successfully!")

print("\nDataset shape:")
print(daily_item.shape)

print("\nFirst five rows:")
print(daily_item.head())

print("\nMissing values:")
print(daily_item.isnull().sum())

print("\nSummary statistics:")
print(daily_item.describe())
