
# Import libraries
import pandas as pd
import re
from pathlib import Path
from sklearn.model_selection import train_test_split

# Load dataset
data_path = Path(
    r"D:\ml-capstone\imdb_reviews\IMDB\DATA\IMDB Dataset.csv"
)

df = pd.read_csv(data_path)

# Display original dataset size
print("Original Dataset Shape:", df.shape)

# Remove duplicate rows
df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:", df.shape)

# Clean review text
def clean_review(text):
    text = re.sub(r"<.*?>", " ", str(text))
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["review"] = df["review"].apply(clean_review)

# Convert sentiment labels to numerical values
df["sentiment"] = df["sentiment"].map({
    "negative": 0,
    "positive": 1
})

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Split features and target
X = df["review"]
y = df["sentiment"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create output directory
output_dir = Path(
    r"D:\ml-capstone\imdb_reviews\processed"
)

output_dir.mkdir(parents=True, exist_ok=True)

# Save processed data
X_train.to_csv(
    output_dir / "X_train.csv",
    index=False
)

X_test.to_csv(
    output_dir / "X_test.csv",
    index=False
)

y_train.to_csv(
    output_dir / "y_train.csv",
    index=False
)

y_test.to_csv(
    output_dir / "y_test.csv",
    index=False
)

# Display results
print("\nPreprocessing Completed")
print("-----------------------")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

print("\nProcessed data saved successfully!")
