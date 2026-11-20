
# Import libraries
import numpy as np
import pandas as pd
from pathlib import Path

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    Conv1D,
    GlobalMaxPooling1D,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load data
data_dir = Path(
    r"D:\ml-capstone\imdb_reviews\processed"
)

X_train = np.load(data_dir / "X_train_padded.npy")
X_test = np.load(data_dir / "X_test_padded.npy")

y_train = np.load(data_dir / "y_train.npy")
y_test = np.load(data_dir / "y_test.npy")

# Load original sequences for padding experiments
import pickle

with open(data_dir / "tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)

import pandas as pd

X_train_text = pd.read_csv(data_dir / "X_train.csv").iloc[:, 0].astype(str)
X_test_text = pd.read_csv(data_dir / "X_test.csv").iloc[:, 0].astype(str)

train_sequences = tokenizer.texts_to_sequences(X_train_text)
test_sequences = tokenizer.texts_to_sequences(X_test_text)

# Experiment function
def run_experiment(
    X_train_data,
    X_test_data,
    y_train,
    y_test,
    depth=1,
    dropout_rate=0.3,
    experiment_name="Experiment"
):

    model = Sequential()

    model.add(
        Embedding(
            input_dim=10000,
            output_dim=64
        )
    )

    model.add(
        Conv1D(
            filters=128,
            kernel_size=5,
            activation="relu"
        )
    )

    if depth == 2:
        model.add(
            Conv1D(
                filters=64,
                kernel_size=3,
                activation="relu"
            )
        )

    model.add(GlobalMaxPooling1D())

    model.add(Dense(64, activation="relu"))
    model.add(Dropout(dropout_rate))
    model.add(Dense(1, activation="sigmoid"))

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

    model.fit(
        X_train_data,
        y_train,
        epochs=8,
        batch_size=64,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=0
    )

    loss, accuracy = model.evaluate(
        X_test_data,
        y_test,
        verbose=0
    )

    print(
        experiment_name,
        "| Accuracy:",
        round(accuracy, 4),
        "| Loss:",
        round(loss, 4)
    )

    return accuracy, loss


# Store results
results = []

# Experiment 1: Model depth
print("\nExperiment 1: Model Depth")
print("-------------------------")

for depth in [1, 2]:

    accuracy, loss = run_experiment(
        X_train,
        X_test,
        y_train,
        y_test,
        depth=depth,
        dropout_rate=0.3,
        experiment_name=f"Depth {depth}"
    )

    results.append({
        "Experiment": "Model Depth",
        "Setting": f"Depth {depth}",
        "Accuracy": accuracy,
        "Loss": loss
    })


# Experiment 2: Dropout
print("\nExperiment 2: Dropout")
print("--------------------")

for dropout_rate in [0.2, 0.3, 0.5]:

    accuracy, loss = run_experiment(
        X_train,
        X_test,
        y_train,
        y_test,
        depth=1,
        dropout_rate=dropout_rate,
        experiment_name=f"Dropout {dropout_rate}"
    )

    results.append({
        "Experiment": "Dropout",
        "Setting": f"Dropout {dropout_rate}",
        "Accuracy": accuracy,
        "Loss": loss
    })


# Experiment 3: Padding Length
print("\nExperiment 3: Padding Length")
print("----------------------------")

for max_length in [150, 300, 400]:

    X_train_new = pad_sequences(
        train_sequences,
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    X_test_new = pad_sequences(
        test_sequences,
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    accuracy, loss = run_experiment(
        X_train_new,
        X_test_new,
        y_train,
        y_test,
        depth=1,
        dropout_rate=0.3,
        experiment_name=f"Padding {max_length}"
    )

    results.append({
        "Experiment": "Padding Length",
        "Setting": f"Padding {max_length}",
        "Accuracy": accuracy,
        "Loss": loss
    })


# Save results
results_dir = Path(
    r"D:\ml-capstone\imdb_reviews\results"
)

results_df = pd.DataFrame(results)

results_df.to_csv(
    results_dir / "imdb_parameter_experiments.csv",
    index=False
)

# Display final results
print("\nFinal Experiment Results")
print("------------------------")
print(results_df.round(4).to_string(index=False))

print("\nParameter experiments completed successfully!")
