
# ==========================================
# Telco Customer Churn - Encoding and Scaling
# ==========================================

# Import libraries
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# Define project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "telco_churn" / "processed"

OUTPUT_DIR = DATA_DIR


# Load training and testing data
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")


# Identify numerical and categorical features
numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()


# Numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# Combine preprocessing steps
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])


# Fit on training data and transform both datasets
X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


# Get feature names after encoding
feature_names = preprocessor.get_feature_names_out()


# Convert processed data to DataFrames
X_train_encoded = pd.DataFrame(
    X_train_processed.toarray()
    if hasattr(X_train_processed, "toarray")
    else X_train_processed,
    columns=feature_names
)

X_test_encoded = pd.DataFrame(
    X_test_processed.toarray()
    if hasattr(X_test_processed, "toarray")
    else X_test_processed,
    columns=feature_names
)


# Create output folder
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Save processed data
X_train_encoded.to_csv(
    OUTPUT_DIR / "X_train_encoded.csv",
    index=False
)

X_test_encoded.to_csv(
    OUTPUT_DIR / "X_test_encoded.csv",
    index=False
)


# Display results
print("Encoding and scaling completed successfully!")

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)

print("\nNumber of numerical features:", len(numerical_features))
print("Number of categorical features:", len(categorical_features))

print("\nTraining data shape:", X_train_encoded.shape)
print("Testing data shape:", X_test_encoded.shape)

print("\nEncoded Feature Names:")
print(X_train_encoded.columns.tolist())

print("\nMissing values in training data:")
print(X_train_encoded.isnull().sum().sum())

print("\nMissing values in testing data:")
print(X_test_encoded.isnull().sum().sum())

print("\nProcessed files saved in:")
print(OUTPUT_DIR)
