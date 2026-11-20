
# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load dataset
data_path = Path(
    r"D:\ml-capstone\imdb_reviews\IMDB\DATA\IMDB Dataset.csv"
)

df = pd.read_csv(data_path)

# Display basic information
print("IMDB Dataset Analysis")
print("---------------------")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Reviews:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Sentiment distribution
print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())

print("\nSentiment Percentage:")
print(
    (df["sentiment"].value_counts(normalize=True) * 100).round(2)
)

# Plot sentiment distribution
plt.figure(figsize=(7, 5))

df["sentiment"].value_counts().plot(
    kind="bar",
    rot=0
)

plt.title("IMDB Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.grid(axis="y", alpha=0.3)

# Save figure
output_dir = Path(r"D:\ml-capstone\figures")
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_dir / "imdb_sentiment_distribution.png"
)

plt.show()

# Calculate review length
df["review_length"] = df["review"].apply(
    lambda x: len(str(x).split())
)

print("\nReview Length Statistics:")
print(df["review_length"].describe())

print("\nIMDB EDA Completed Successfully!")
