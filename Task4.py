import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Load the dataset
print("Loading dataset...")
url = "https://raw.githubusercontent.com/Prodigy-InfoTech/data-science-datasets/main/Task%204/twitter_training.csv"
df = pd.read_csv(url)

# Add proper column names
df.columns = ['ID', 'Brand', 'Sentiment', 'Text']

# Clean the data
df_clean = df.dropna().drop_duplicates()

# Basic text preprocessing function
def clean_text(text):
    if isinstance(text, str):
        text = re.sub(r'http\S+', '', text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = text.lower().strip()
        return text
    return ""

# Apply text cleaning
df_clean['Cleaned_Text'] = df_clean['Text'].apply(clean_text)
df_clean = df_clean[df_clean['Cleaned_Text'].str.len() > 10]
df_clean['Text_Length'] = df_clean['Cleaned_Text'].str.len()
df_clean['Word_Count'] = df_clean['Cleaned_Text'].str.split().str.len()

print("Dataset Shape:", df_clean.shape)
print("\nSentiment Distribution:")
print(df_clean['Sentiment'].value_counts())

# Function for getting top words
def get_top_words(texts, n=20):
    all_words = ' '.join(texts).split()
    word_freq = Counter(all_words)
    stop_words = {'the', 'and', 'is', 'in', 'to', 'of', 'a', 'for', 'on', 'with', 'at', 'by', 'this', 'that', 'it', 'are', 'be', 'as', 'was', 'but', 'not', 'have', 'has', 'had', 'up', 'all', 'out', 'so', 'if', 'or', 'what', 'there', 'about', 'who', 'get', 'which', 'when', 'where', 'how', 'why', 'can', 'will', 'just', 'should', 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', 'couldn', 'didn', 'doesn', 'hadn', 'hasn', 'haven', 'isn', 'ma', 'mightn', 'mustn', 'needn', 'shan', 'shouldn', 'wasn', 'weren', 'won', 'wouldn'}
    filtered_words = {word: count for word, count in word_freq.items() 
                     if word not in stop_words and len(word) > 2}
    return Counter(filtered_words).most_common(n)

# FIGURE 1: Sentiment Distribution Pie Chart
plt.figure(figsize=(10, 8))
sentiment_counts = df_clean['Sentiment'].value_counts()
colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']
plt.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%', 
        colors=colors, startangle=90)
plt.title('Overall Sentiment Distribution')
plt.show()

# FIGURE 2: Sentiment by Brand (Top 10 brands)
plt.figure(figsize=(12, 8))
top_brands = df_clean['Brand'].value_counts().head(10).index
brand_sentiment = df_clean[df_clean['Brand'].isin(top_brands)].groupby(['Brand', 'Sentiment']).size().unstack()
brand_sentiment.plot(kind='bar', stacked=True)
plt.title('Sentiment Distribution by Top 10 Brands')
plt.xticks(rotation=45)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# FIGURE 3: Sentiment Proportion by Brand
plt.figure(figsize=(12, 8))
brand_sentiment_pct = brand_sentiment.div(brand_sentiment.sum(axis=1), axis=0)
brand_sentiment_pct.plot(kind='bar', stacked=True)
plt.title('Sentiment Proportion by Brand')
plt.xticks(rotation=45)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# FIGURE 4: Text Length Analysis by Sentiment
plt.figure(figsize=(10, 6))
sns.boxplot(data=df_clean, x='Sentiment', y='Text_Length')
plt.title('Text Length by Sentiment')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# FIGURE 5: Word Count Analysis by Sentiment
plt.figure(figsize=(10, 6))
sns.boxplot(data=df_clean, x='Sentiment', y='Word_Count')
plt.title('Word Count by Sentiment')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# FIGURE 6: Brand-wise Sentiment Heatmap
plt.figure(figsize=(12, 8))
brand_sentiment_pivot = df_clean.groupby(['Brand', 'Sentiment']).size().unstack().fillna(0)
brand_sentiment_norm = brand_sentiment_pivot.div(brand_sentiment_pivot.sum(axis=1), axis=0)
sns.heatmap(brand_sentiment_norm.head(15), annot=True, cmap='YlOrRd', fmt='.2f')
plt.title('Sentiment Proportion Heatmap (Top 15 Brands)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# FIGURE 7-10: Word Clouds for each sentiment
def generate_wordcloud(texts, title):
    wordcloud = WordCloud(width=800, height=400, 
                         background_color='white',
                         max_words=100,
                         colormap='viridis').generate(' '.join(texts))
    
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.title(f'Word Cloud: {title} Sentiment')
    plt.axis('off')
    plt.tight_layout()
    plt.show()

sentiments = df_clean['Sentiment'].unique()

for sentiment in sentiments:
    texts = df_clean[df_clean['Sentiment'] == sentiment]['Cleaned_Text'].tolist()
    generate_wordcloud(texts, sentiment)

# FIGURE 11-14: Most Common Words by Sentiment (Separate figures for each sentiment)
colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']

for i, sentiment in enumerate(sentiments):
    plt.figure(figsize=(10, 6))
    texts = df_clean[df_clean['Sentiment'] == sentiment]['Cleaned_Text'].tolist()
    top_words = get_top_words(texts, 15)
    
    words, counts = zip(*top_words)
    plt.barh(words, counts, color=colors[i])
    plt.title(f'Top Words: {sentiment} Sentiment')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

# FIGURE 15: Brand Performance Ratio
plt.figure(figsize=(12, 6))
brand_performance = df_clean.groupby('Brand')['Sentiment'].apply(
    lambda x: (x == 'Positive').sum() / (x == 'Negative').sum() if (x == 'Negative').sum() > 0 else float('inf')
).sort_values(ascending=False)

# Filter out infinite values and take top 10
brand_performance_filtered = brand_performance[brand_performance != float('inf')].head(10)
brand_performance_filtered.plot(kind='bar')
plt.title('Brand Performance Ratio (Positive/Negative)')
plt.ylabel('Positive to Negative Ratio')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# FIGURE 16: Correlation Heatmap
plt.figure(figsize=(8, 6))
sentiment_mapping = {'Negative': 0, 'Neutral': 1, 'Positive': 2, 'Irrelevant': 3}
df_clean['Sentiment_Num'] = df_clean['Sentiment'].map(sentiment_mapping)
correlation = df_clean[['Sentiment_Num', 'Text_Length', 'Word_Count']].corr()

sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, square=True)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()

# FIGURE 17: Brand-wise Sentiment Count (Bar plot)
plt.figure(figsize=(12, 8))
top_15_brands = df_clean['Brand'].value_counts().head(15).index
brand_sentiment_top15 = df_clean[df_clean['Brand'].isin(top_15_brands)].groupby(['Brand', 'Sentiment']).size().unstack()
brand_sentiment_top15.plot(kind='bar')
plt.title('Sentiment Count for Top 15 Brands')
plt.xlabel('Brand')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.legend(title='Sentiment')
plt.tight_layout()
plt.show()

# FIGURE 18: Sentiment Distribution by Text Length Categories
plt.figure(figsize=(10, 6))
df_clean['Text_Length_Category'] = pd.cut(df_clean['Text_Length'], 
                                        bins=[0, 50, 100, 150, 200, df_clean['Text_Length'].max()],
                                        labels=['0-50', '51-100', '101-150', '151-200', '200+'])

length_sentiment = pd.crosstab(df_clean['Text_Length_Category'], df_clean['Sentiment'], normalize='index')
length_sentiment.plot(kind='bar', stacked=True)
plt.title('Sentiment Distribution by Text Length Category')
plt.xlabel('Text Length Category')
plt.ylabel('Proportion')
plt.xticks(rotation=45)
plt.legend(title='Sentiment')
plt.tight_layout()
plt.show()

# FIGURE 19: Sentiment Distribution across Brands (Horizontal bar plot)
plt.figure(figsize=(12, 10))
top_10_brands = df_clean['Brand'].value_counts().head(10).index
brand_sentiment_top10 = df_clean[df_clean['Brand'].isin(top_10_brands)].groupby(['Brand', 'Sentiment']).size().unstack()
brand_sentiment_top10.plot(kind='barh', stacked=True)
plt.title('Sentiment Distribution for Top 10 Brands')
plt.xlabel('Count')
plt.ylabel('Brand')
plt.legend(title='Sentiment')
plt.tight_layout()
plt.show()

# FIGURE 20: Violin plot showing text length distribution by sentiment
plt.figure(figsize=(12, 6))
sns.violinplot(data=df_clean, x='Sentiment', y='Text_Length')
plt.title('Text Length Distribution by Sentiment (Violin Plot)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Print detailed analysis summary
print("\n" + "="*50)
print("ANALYSIS SUMMARY")
print("="*50)

print(f"\nTotal tweets analyzed: {len(df_clean):,}")
print(f"Number of unique brands: {df_clean['Brand'].nunique()}")
print(f"Date range: Not available in this dataset")

print("\nSentiment Distribution:")
for sentiment, count in df_clean['Sentiment'].value_counts().items():
    percentage = (count / len(df_clean)) * 100
    print(f"  {sentiment}: {count:,} tweets ({percentage:.1f}%)")

print(f"\nAverage text length: {df_clean['Text_Length'].mean():.1f} characters")
print(f"Average word count: {df_clean['Word_Count'].mean():.1f} words")

# Top 5 brands by mention count
top_brands = df_clean['Brand'].value_counts().head(5)
print(f"\nTop 5 brands by mention count:")
for brand, count in top_brands.items():
    print(f"  {brand}: {count:,} mentions")

# Sentiment analysis by top brands
print(f"\nSentiment Analysis for Top Brands:")
for brand in top_brands.index:
    brand_data = df_clean[df_clean['Brand'] == brand]
    positive_pct = (brand_data['Sentiment'] == 'Positive').sum() / len(brand_data) * 100
    negative_pct = (brand_data['Sentiment'] == 'Negative').sum() / len(brand_data) * 100
    print(f"  {brand}: Positive {positive_pct:.1f}%, Negative {negative_pct:.1f}%")

print("\nAnalysis completed! All visualizations have been displayed.")