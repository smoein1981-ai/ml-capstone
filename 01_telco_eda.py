
# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Define project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "telco_churn" / "Telco-Customer-Churn.csv"

FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Initial data exploration
print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Churn distribution
print("\nChurn Distribution:")
print(df["Churn"].value_counts())

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check rows with missing TotalCharges
print("\nRows with Missing TotalCharges:")
print(
    df[df["TotalCharges"].isnull()][
        ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    ]
)

# Fill missing values with zero
df["TotalCharges"] = df["TotalCharges"].fillna(0)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nFinal Dataset Shape:")
print(df.shape)

# Churn Distribution Plot
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.savefig(FIGURES_DIR / "churn_distribution.png")
plt.show()

# Monthly Charges Distribution
plt.figure(figsize=(7, 5))
sns.histplot(data=df, x="MonthlyCharges", kde=True)
plt.title("Monthly Charges Distribution")
plt.xlabel("Monthly Charges")
plt.ylabel("Frequency")
plt.savefig(FIGURES_DIR / "monthly_charges.png")
plt.show()

# Churn by Contract Type
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.savefig(FIGURES_DIR / "churn_by_contract.png")
plt.show()

# Churn Rate by Contract Type
churn_rate = df.groupby("Contract")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
)

print("\nChurn Rate by Contract Type:")
print(churn_rate)

plt.figure(figsize=(8, 5))
sns.barplot(x=churn_rate.index, y=churn_rate.values)
plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.savefig(FIGURES_DIR / "churn_rate_by_contract.png")
plt.show()

# Churn Rate by Tenure Group
df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12", "13-24", "25-48", "49-72"]
)

tenure_churn = df.groupby(
    "TenureGroup", observed=False
)["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
)

print("\nChurn Rate by Tenure Group:")
print(tenure_churn)

plt.figure(figsize=(8, 5))
sns.barplot(x=tenure_churn.index, y=tenure_churn.values)
plt.title("Churn Rate by Tenure Group")
plt.xlabel("Tenure (Months)")
plt.ylabel("Churn Rate (%)")
plt.savefig(FIGURES_DIR / "churn_rate_by_tenure.png")
plt.show()
