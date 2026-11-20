
# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter
import re
from wordcloud import WordCloud
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Load dataset
data_path = Path(
    r"D:\ml-capstone\imdb_reviews\IMDB\DATA\IMDB Dataset.csv"
)

df = pd.read_csv(data_path)


# Clean review text
def clean_text(text):
    text = re.sub(r"<.*?>", " ", str(text))
    text = text.lower()

    # Handle contractions
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"'re\b", " are", text)
    text = re.sub(r"'ve\b", " have", text)
    text = re.sub(r"'ll\b", " will", text)
    text = re.sub(r"'m\b", " am", text)
    text = re.sub(r"'s\b", "", text)
    text = re.sub(r"'d\b", " would", text)

    # Remove special characters
    text = re.sub(r"[^a-z\s]", " ", text)

    words = text.split()

    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
        and len(word) > 1
    ]

    return words



# Separate positive and negative reviews
positive_reviews = df[
    df["sentiment"] == "positive"
]["review"]

negative_reviews = df[
    df["sentiment"] == "negative"
]["review"]


# Count positive words
positive_words = []

for review in positive_reviews:
    positive_words.extend(clean_text(review))

positive_counter = Counter(positive_words)


# Count negative words
negative_words = []

for review in negative_reviews:
    negative_words.extend(clean_text(review))

negative_counter = Counter(negative_words)


# Display most common words
print("Top 20 Positive Words")
print("---------------------")
print(positive_counter.most_common(20))

print("\nTop 20 Negative Words")
print("---------------------")
print(negative_counter.most_common(20))


# Create output directory
output_dir = Path(r"D:\ml-capstone\figures")
output_dir.mkdir(parents=True, exist_ok=True)


# Positive Word Cloud
positive_wordcloud = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate_from_frequencies(positive_counter)

plt.figure(figsize=(12, 6))
plt.imshow(positive_wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Positive Reviews Word Cloud")

plt.savefig(
    output_dir / "imdb_positive_wordcloud.png"
)

plt.show()


# Negative Word Cloud
negative_wordcloud = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate_from_frequencies(negative_counter)

plt.figure(figsize=(12, 6))
plt.imshow(negative_wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Negative Reviews Word Cloud")

plt.savefig(
    output_dir / "imdb_negative_wordcloud.png"
)

plt.show()


print("\nText Analysis Completed Successfully!")
