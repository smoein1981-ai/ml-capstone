
# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Embedding,
    GlobalAveragePooling1D,
    LSTM,
    Conv1D,
    GlobalMaxPooling1D,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import EarlyStopping

# Load processed data
data_dir = Path(
    r"D:\ml-capstone\imdb_reviews\processed"
)

X_train = np.load(data_dir / "X_train_padded.npy")
y_train = np.load(data_dir / "y_train.npy")

# Create output directory
results_dir = Path(
    r"D:\ml-capstone\imdb_reviews\results"
)
results_dir.mkdir(parents=True, exist_ok=True)

# Define models
def build_dense_model():
    model = Sequential([
        Input(shape=(300,)),
        Embedding(10000, 64),
        GlobalAveragePooling1D(),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    return model


def build_lstm_model():
    model = Sequential([
        Input(shape=(300,)),
        Embedding(10000, 64),
        LSTM(64),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    return model


def build_cnn_model():
    model = Sequential([
        Input(shape=(300,)),
        Embedding(10000, 64),
        Conv1D(128, 5, activation="relu"),
        GlobalMaxPooling1D(),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid")
    ])
    return model


# Store model builders
model_builders = {
    "Dense": build_dense_model,
    "LSTM": build_lstm_model,
    "CNN": build_cnn_model
}

histories = {}

# Train each model and save history
for model_name, builder in model_builders.items():

    print("\nTraining", model_name, "Model")
    print("----------------------------")

    model = builder()

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1
    )

    # Save training history
    history_df = pd.DataFrame(history.history)

    history_df.to_csv(
        results_dir / f"{model_name.lower()}_history.csv",
        index=False
    )

    histories[model_name] = history.history

    print(model_name, "training completed.")

# Plot accuracy curves
plt.figure(figsize=(10, 6))

for name, history in histories.items():
    plt.plot(
        history["accuracy"],
        label=f"{name} Training"
    )

    plt.plot(
        history["val_accuracy"],
        linestyle="--",
        label=f"{name} Validation"
    )

plt.title("IMDB Models - Accuracy Learning Curves")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.tight_layout()

plt.savefig(
    results_dir / "imdb_learning_curves_accuracy.png"
)
plt.close()

# Plot loss curves
plt.figure(figsize=(10, 6))

for name, history in histories.items():
    plt.plot(
        history["loss"],
        label=f"{name} Training"
    )

    plt.plot(
        history["val_loss"],
        linestyle="--",
        label=f"{name} Validation"
    )

plt.title("IMDB Models - Loss Learning Curves")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.tight_layout()

plt.savefig(
    results_dir / "imdb_learning_curves_loss.png"
)
plt.close()

print("\nLearning curves completed successfully!")
print("History files and plots saved in:", results_dir)
