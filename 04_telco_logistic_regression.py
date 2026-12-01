
# ==========================================
# Telco Customer Churn - Logistic Regression
# ==========================================

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

# Define project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "telco_churn" / "processed"
FIGURES_DIR = BASE_DIR / "figures"

# Create figures directory if it does not exist
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load encoded data
X_train = pd.read_csv(DATA_DIR / "X_train_encoded.csv")
X_test = pd.read_csv(DATA_DIR / "X_test_encoded.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()
# Check number of samples
if len(X_train) != len(y_train):
    raise ValueError("Training data and labels have different sizes!")

if len(X_test) != len(y_test):
    raise ValueError("Testing data and labels have different sizes!")
# Check data dimensions
print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Check feature consistency
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing features do not match!")

# Create Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Display evaluation results
print("\nLogistic Regression Results")
print("---------------------------")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))

# Display classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["No Churn", "Churn"]
    )
)

# Plot confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["No Churn", "Churn"],
    cmap="Blues"
)

plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()

# Save confusion matrix
figure_path = FIGURES_DIR / "logistic_regression_confusion_matrix.png"

plt.savefig(figure_path, dpi=300, bbox_inches="tight")

print("\nConfusion Matrix saved to:")
print(figure_path)

plt.show()
plt.close()
