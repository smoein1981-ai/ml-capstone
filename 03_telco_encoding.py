
# Import libraries
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Load training and testing data
data_dir = Path("data/telco_churn/processed")

X_train = pd.read_csv(data_dir / "X_train.csv")
X_test = pd.read_csv(data_dir / "X_test.csv")

# Identify numerical and categorical features
numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["str", "object"]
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

# Save processed data
output_dir = Path("data/telco_churn/processed")
output_dir.mkdir(parents=True, exist_ok=True)

pd.DataFrame(
    X_train_processed
).to_csv(output_dir / "X_train_encoded.csv", index=False)

pd.DataFrame(
    X_test_processed
).to_csv(output_dir / "X_test_encoded.csv", index=False)

# Display results
print("Encoding and scaling completed successfully!")

print("\nNumber of numerical features:", len(numerical_features))
print("Number of categorical features:", len(categorical_features))

print("\nTraining data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)

print("\nMissing values in training data:",
      pd.DataFrame(X_train_processed).isnull().sum().sum())

print("\nMissing values in testing data:",
      pd.DataFrame(X_test_processed).isnull().sum().sum())