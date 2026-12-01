
# ==========================================
# Telco Customer Churn - Data Preprocessing
# ==========================================

# Import libraries
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


# Define project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "telco_churn" / "Telco-Customer-Churn.csv"

OUTPUT_DIR = BASE_DIR / "data" / "telco_churn" / "processed"


# Load dataset
df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:")
print(df.shape)


# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)


# Check missing values
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())


# Handle missing values
df["TotalCharges"] = df["TotalCharges"].fillna(0)


# Remove unnecessary columns
df = df.drop(columns=["customerID"])


# Separate features and target
X = df.drop(columns=["Churn"])

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})


# Check target values
if y.isnull().any():
    raise ValueError("Some target values could not be converted!")


# Split numerical and categorical columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()


# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Create output folder
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Save training and testing data
X_train.to_csv(
    OUTPUT_DIR / "X_train.csv",
    index=False
)

X_test.to_csv(
    OUTPUT_DIR / "X_test.csv",
    index=False
)

y_train.to_csv(
    OUTPUT_DIR / "y_train.csv",
    index=False
)

y_test.to_csv(
    OUTPUT_DIR / "y_test.csv",
    index=False
)


# Display preprocessing results
print("\nData preprocessing completed successfully!")


print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)


print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)


print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())


print("\nMissing Values in Training Data:")
print(X_train.isnull().sum().sum())

print("\nMissing Values in Testing Data:")
print(X_test.isnull().sum().sum())


print("\nProcessed files saved in:")
print(OUTPUT_DIR)
