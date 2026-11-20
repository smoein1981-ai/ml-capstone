# Import libraries
import pandas as pd
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# Load processed data
data_dir = Path("data/telco_churn/processed")

X_train = pd.read_csv(data_dir / "X_train_encoded.csv")
X_test = pd.read_csv(data_dir / "X_test_encoded.csv")

y_train = pd.read_csv(data_dir / "y_train.csv").squeeze()
y_test = pd.read_csv(data_dir / "y_test.csv").squeeze()

# Create KNN model
model = KNeighborsClassifier(n_neighbors=5)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("KNN Results")
print("---------------------------")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1-score:", round(f1_score(y_test, y_pred), 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))