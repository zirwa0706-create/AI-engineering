"""
============================================================
 STEP: NEWS FEATURE ENGINEERING
============================================================
Purpose:
    Turn raw news articles into daily, per-company numbers a model can use.

    Plain-English explanation of each feature we create:

    - news_count:
        How many articles were published about this company, this day.
        More news = more investor attention (positive or negative).

    - avg_sentiment:
        Average "mood" of the day's articles, from -1 (very negative)
        to +1 (very positive). We use a tool called VADER, which reads
        text and scores its tone automatically - no training needed,
        it's a ready-made, well-tested tool.

    - positive_ratio / negative_ratio:
        Out of all articles that day, what fraction were clearly
        positive vs clearly negative in tone?

    - negative_news_ratio:
        Same as negative_ratio, kept as its own clearly-named column
        since the project specifically asks for this signal.

    - sentiment_change:
        How much today's average sentiment differs from yesterday's.
        A sudden mood swing (e.g. from neutral to very negative) can
        matter more than the absolute sentiment level itself.

    - tfidf_0, tfidf_1, ... (TF-IDF features):
        TF-IDF stands for "Term Frequency - Inverse Document Frequency".
        In simple terms: it scores words by how distinctive they are.
        Common words like "the" or "stock" get a LOW score (they appear
        everywhere, so they don't tell us much). Rarer, more specific
        words get a HIGHER score (they signal what's actually unique
        about this article, e.g. "bankruptcy" or "acquisition").
        We keep only the top N most useful words (set below) to keep
        things simple and fast, and average them per company per day.

Folder structure (auto-created by this script):
    stock_downside_risk_assessment/
        Data_cleaning/data/cleaned/news/news_cleaned.csv   <-- we read from here
        Feature_engineering/                                <-- this script lives here
            news_features.py
            data/
                news_features/news_features.csv             <-- we write here

Place this script directly inside "Feature_engineering", next to
price_features.py.
============================================================
"""

import os
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_NEWS_FILE = os.path.join(BASE_DIR, "..", "Data_cleaning", "data", "cleaned", "news", "news_cleaned.csv")
OUTPUT_NEWS_FOLDER = os.path.join(BASE_DIR, "data", "news_features")
OUTPUT_NEWS_FILE = os.path.join(OUTPUT_NEWS_FOLDER, "news_features.csv")

# A sentiment score above this = "positive", below the negative of this = "negative"
# 0.05 is VADER's own standard recommended threshold.
SENTIMENT_THRESHOLD = 0.05

# How many top distinctive words to keep from TF-IDF (keeps things simple & fast)
TFIDF_MAX_FEATURES = 50
# ---------------------------------------------------------------


def score_sentiment(df):
    print("[STEP 1] Scoring sentiment of every article (this reads each summary once)...\n")
    analyzer = SentimentIntensityAnalyzer()

    sentiments = []
    for text in tqdm(df["Textrank_summary"], desc="Scoring sentiment", unit="article"):
        score = analyzer.polarity_scores(str(text))["compound"]  # a single number from -1 to +1
        sentiments.append(score)

    df["sentiment"] = sentiments
    return df


def build_tfidf_features(df):
    print("\n[STEP 2] Building TF-IDF features from article text...\n")

    vectorizer = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(df["Textrank_summary"].astype(str))

    tfidf_columns = [f"tfidf_{i}" for i in range(TFIDF_MAX_FEATURES)]
    tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf_columns, index=df.index)

    print(f"Done. Learned {TFIDF_MAX_FEATURES} distinctive keywords from the whole news set.")
    print(f"Example keywords found: {list(vectorizer.get_feature_names_out()[:10])}")

    return pd.concat([df, tfidf_df], axis=1), tfidf_columns


def aggregate_daily_features(df, tfidf_columns):
    print("\n[STEP 3] Combining everything into one row per company per day...\n")

    df["is_positive"] = df["sentiment"] > SENTIMENT_THRESHOLD
    df["is_negative"] = df["sentiment"] < -SENTIMENT_THRESHOLD

    agg_dict = {
        "sentiment": "mean",
        "is_positive": "mean",   # mean of True/False = the fraction that were positive
        "is_negative": "mean",   # same trick = negative_news_ratio
    }
    for col in tfidf_columns:
        agg_dict[col] = "mean"

    daily = df.groupby(["Date", "Stock_symbol"]).agg(agg_dict)
    daily["news_count"] = df.groupby(["Date", "Stock_symbol"]).size()
    daily = daily.reset_index()

    daily = daily.rename(columns={
        "sentiment": "avg_sentiment",
        "is_positive": "positive_ratio",
        "is_negative": "negative_news_ratio",
    })

    # Sentiment change: compare today's avg sentiment to yesterday's, PER COMPANY
    daily = daily.sort_values(["Stock_symbol", "Date"])
    daily["sentiment_change"] = daily.groupby("Stock_symbol")["avg_sentiment"].diff()

    return daily


def main():
    os.makedirs(OUTPUT_NEWS_FOLDER, exist_ok=True)

    print("Loading cleaned news data...\n")
    df = pd.read_csv(INPUT_NEWS_FILE)
    print(f"Loaded {len(df)} articles.\n")

    df = score_sentiment(df)
    df, tfidf_columns = build_tfidf_features(df)
    daily = aggregate_daily_features(df, tfidf_columns)

    daily.to_csv(OUTPUT_NEWS_FILE, index=False)

    print(f"\nDone. Final daily news features: {len(daily)} rows")
    print(f"(one row per company per day THAT HAD news -- days with zero news simply won't")
    print(f"appear here, we'll handle that when we merge with price data next)")
    print(f"\nSaved to: {OUTPUT_NEWS_FILE}")


if __name__ == "__main__":
    main()
