import pandas as pd

file_path = r"D:\ml-capstone\data\telco_churn\Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

print("Dataset shape:", df.shape)
print("Unique customer IDs:", df["customerID"].nunique())
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate customer IDs:", df["customerID"].duplicated().sum())
print("Missing values:")
print(df.isnull().sum())