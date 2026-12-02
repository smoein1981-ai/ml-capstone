
# ==========================================
# Telco Customer Churn - Neural Network
# ==========================================

# Import libraries
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# Set random seed for reproducibility
tf.keras.utils.set_random_seed(42)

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

# Check data dimensions
print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Check feature consistency
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing features do not match!")

# Check number of samples
if len(X_train) != len(y_train):
    raise ValueError("Training data and labels have different sizes!")

if len(X_test) != len(y_test):
    raise ValueError("Testing data and labels have different sizes!")

# Check missing values
if X_train.isnull().sum().sum() > 0:
    raise ValueError("Training data contains missing values!")

if X_test.isnull().sum().sum() > 0:
    raise ValueError("Testing data contains missing values!")

# Create Neural Network model
model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dense(16, activation="relu"),
    Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display model architecture
model.summary()

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# Make predictions
y_probability = model.predict(X_test, verbose=0)
y_pred = (y_probability > 0.5).astype(int).flatten()

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Display evaluation results
print("\nNeural Network Results")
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

# Plot training and validation accuracy
plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Neural Network - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(
    FIGURES_DIR / "neural_network_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Plot training and validation loss
plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Neural Network - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    FIGURES_DIR / "neural_network_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\nPlots saved successfully in the figures directory.")
