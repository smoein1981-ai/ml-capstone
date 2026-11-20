
# Import libraries
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GlobalAveragePooling1D
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Load processed data
data_dir = Path(
    r"D:\ml-capstone\imdb_reviews\processed"
)

X_train = np.load(data_dir / "X_train_padded.npy")
X_test = np.load(data_dir / "X_test_padded.npy")

y_train = np.load(data_dir / "y_train.npy")
y_test = np.load(data_dir / "y_test.npy")

# Define model parameters
vocab_size = 10000
embedding_dim = 64
max_length = 300

# Build Dense Neural Network
model = Sequential([
    Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        input_length=max_length
    ),
    GlobalAveragePooling1D(),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display model structure
model.summary()

# Early stopping
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# Evaluate model
loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nDense Neural Network Results")
print("----------------------------")
print("Test Loss:", round(loss, 4))
print("Test Accuracy:", round(accuracy, 4))

# Create output directory
output_dir = Path(
    r"D:\ml-capstone\imdb_reviews\results"
)
output_dir.mkdir(parents=True, exist_ok=True)

# Save model
model.save(output_dir / "dense_model.keras")

# Plot training and validation accuracy
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Dense Model Accuracy")
plt.legend()
plt.grid()
plt.savefig(output_dir / "dense_accuracy.png")
plt.close()

# Plot training and validation loss
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Dense Model Loss")
plt.legend()
plt.grid()
plt.savefig(output_dir / "dense_loss.png")
plt.close()

print("\nModel and plots saved successfully!")
