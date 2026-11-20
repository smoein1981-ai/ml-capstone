

# Import libraries
import pandas as pd
import numpy as np
from pathlib import Path
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# Load preprocessed data
input_dir = Path(
    r"D:\ml-capstone\imdb_reviews\processed"
)

X_train = pd.read_csv(input_dir / "X_train.csv").iloc[:, 0].astype(str)
X_test = pd.read_csv(input_dir / "X_test.csv").iloc[:, 0].astype(str)

y_train = pd.read_csv(input_dir / "y_train.csv").iloc[:, 0]
y_test = pd.read_csv(input_dir / "y_test.csv").iloc[:, 0]

# Set tokenizer parameters
vocab_size = 10000
max_length = 300

# Create tokenizer
tokenizer = Tokenizer(
    num_words=vocab_size,
    oov_token="<OOV>"
)

# Fit tokenizer only on training data
tokenizer.fit_on_texts(X_train)

# Convert text to sequences
X_train_sequences = tokenizer.texts_to_sequences(X_train)
X_test_sequences = tokenizer.texts_to_sequences(X_test)

# Apply padding
X_train_padded = pad_sequences(
    X_train_sequences,
    maxlen=max_length,
    padding="post",
    truncating="post"
)

X_test_padded = pad_sequences(
    X_test_sequences,
    maxlen=max_length,
    padding="post",
    truncating="post"
)

# Create output directory
output_dir = Path(
    r"D:\ml-capstone\imdb_reviews\processed"
)

# Save padded sequences
np.save(output_dir / "X_train_padded.npy", X_train_padded)
np.save(output_dir / "X_test_padded.npy", X_test_padded)

# Save labels
np.save(output_dir / "y_train.npy", y_train.to_numpy())
np.save(output_dir / "y_test.npy", y_test.to_numpy())

# Save tokenizer
with open(output_dir / "tokenizer.pkl", "wb") as file:
    pickle.dump(tokenizer, file)

# Display results
print("Tokenization and Padding Completed")
print("-----------------------------------")
print("Vocabulary size:", len(tokenizer.word_index))
print("Maximum sequence length:", max_length)
print("Training data shape:", X_train_padded.shape)
print("Testing data shape:", X_test_padded.shape)
print("Training labels shape:", y_train.shape)
print("Testing labels shape:", y_test.shape)
print("\nFiles saved successfully!")
