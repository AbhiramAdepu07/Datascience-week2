import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load your dataset
df = pd.read_csv(r"C:\Users\abhir\OneDrive\Desktop\imdb_top_1000.csv")

# Quick check of columns
print(df.columns)

# 1. Countplot of sentiment distribution
plt.figure(figsize=(6,4))
sns.countplot(x="sentiment", data=df)
plt.title("Sentiment Distribution")
plt.savefig("sentiment_distribution.png")
plt.show()

# 2. Word count distribution
df["word_count"] = df["review"].apply(lambda x: len(str(x).split()))
plt.figure(figsize=(6,4))
sns.histplot(df["word_count"], bins=30, kde=True)
plt.title("Word Count Distribution")
plt.savefig("word_count_distribution.png")
plt.show()

# 3. Average word count per sentiment
plt.figure(figsize=(6,4))
sns.boxplot(x="sentiment", y="word_count", data=df)
plt.title("Word Count by Sentiment")
plt.savefig("word_count_by_sentiment.png")
plt.show()

# 4. Sentiment proportion pie chart
sentiment_counts = df["sentiment"].value_counts()
plt.figure(figsize=(6,6))
plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', startangle=90)
plt.title("Sentiment Proportion")
plt.savefig("sentiment_pie.png")
plt.show()

# 5. Top 20 most common words (simple frequency)
from collections import Counter
import re

all_words = " ".join(df["review"]).lower()
words = re.findall(r'\w+', all_words)
common_words = Counter(words).most_common(20)

words_df = pd.DataFrame(common_words, columns=["word","count"])
plt.figure(figsize=(10,6))
sns.barplot(x="word", y="count", data=words_df)
plt.title("Top 20 Most Common Words")
plt.xticks(rotation=45)
plt.savefig("common_words.png")
plt.show()
