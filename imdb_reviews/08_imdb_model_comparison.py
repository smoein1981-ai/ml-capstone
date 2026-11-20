
# Import libraries
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load test data
data_dir = Path(
    r"D:\ml-capstone\imdb_reviews\processed"
)

X_test = np.load(data_dir / "X_test_padded.npy")
y_test = np.load(data_dir / "y_test.npy")

# Load trained models
results_dir = Path(
    r"D:\ml-capstone\imdb_reviews\results"
)

models = {
    "Dense": load_model(results_dir / "dense_model.keras"),
    "LSTM": load_model(results_dir / "lstm_model.keras"),
    "CNN": load_model(results_dir / "cnn_model.keras")
}

# Store comparison results
comparison_results = []

# Create a figure for confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Evaluate each model
for index, (name, model) in enumerate(models.items()):

    # Predict sentiment
    predictions = model.predict(X_test, verbose=0)

    y_pred = (predictions >= 0.5).astype(int).flatten()

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    comparison_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    })

    # Print classification report
    print("\n", name, "Classification Report")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"]
    ))

    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=axes[index]
    )

    axes[index].set_title(name)
    axes[index].set_xlabel("Predicted")
    axes[index].set_ylabel("Actual")

# Save confusion matrices
plt.tight_layout()
plt.savefig(results_dir / "imdb_confusion_matrices.png")
plt.close()

# Create comparison DataFrame
comparison_df = pd.DataFrame(comparison_results)

# Display comparison
print("\nModel Comparison")
print("----------------")
print(comparison_df.round(4).to_string(index=False))

# Save comparison results
comparison_df.to_csv(
    results_dir / "imdb_model_comparison.csv",
    index=False
)

# Plot metric comparison
comparison_df.set_index("Model").plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("IMDB Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Model")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.grid(axis="y")
plt.tight_layout()

plt.savefig(results_dir / "imdb_model_comparison.png")
plt.close()

print("\nComparison completed successfully!")
print("Results saved in:", results_dir)
