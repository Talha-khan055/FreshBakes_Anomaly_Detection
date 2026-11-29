
import pandas as pd

# Load the cleaned dataset from Task 1
df = pd.read_csv("data/cleaned_bakery_sales.csv")

# Display basic dataset information
print("Dataset loaded successfully!")

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())
