"""
============================================================
 STEP: BUILD FINAL DATASET (merge features + create target)
============================================================
Purpose:
    Combine everything we've built so far into ONE clean file ready
    for model training:

    1. Load all companies' price features and stack them together.
    2. Load news features, and merge them in by date + company.
       - Days with NO news get filled in as: news_count = 0,
         sentiment = 0 (neutral), etc. This is a deliberate choice:
         "no news that day" is real, useful information -- not
         something broken that needs to be dropped.
    3. Build the TARGET variable: for each day, look at the next 20
       trading days and find the lowest price reached. Turn that into
       a percentage decline from today's closing price. This is what
       our model will learn to predict.
    4. Trim the final dataset down to our real target range (2015-2022).
       (Remember: we kept extra buffer data before/after this range
       just so features and the target could be calculated correctly
       at the edges -- now we cut that buffer away.)

Folder structure (auto-created by this script):
    stock_downside_risk_assessment/
        Feature_engineering/data/price_features/...     <-- read from here
        Feature_engineering/data/news_features/...       <-- read from here
        Dataset_preparation/                             <-- this script lives here
            build_dataset.py
            data/
                final_dataset.csv                        <-- final output

Place this script directly inside a NEW folder called "Dataset_preparation",
next to "Feature_engineering".
============================================================
"""

import os
import pandas as pd
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PRICE_FEATURES_FOLDER = os.path.join(BASE_DIR, "..", "Feature_engineering", "data", "price_features")
NEWS_FEATURES_FILE = os.path.join(BASE_DIR, "..", "Feature_engineering", "data", "news_features", "news_features.csv")

OUTPUT_FOLDER = os.path.join(BASE_DIR, "data")
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, "final_dataset.csv")

TARGET_HORIZON_DAYS = 20     # how many trading days ahead we look for the worst price
FINAL_START_DATE = "2015-01-01"
FINAL_END_DATE = "2022-12-31"
# ---------------------------------------------------------------


def load_all_price_features():
    print("[STEP 1] Loading price features for all companies...\n")
    files = [f for f in os.listdir(PRICE_FEATURES_FOLDER) if f.endswith(".csv")]

    all_dfs = []
    for filename in tqdm(files, desc="Loading price features", unit="company"):
        ticker = filename.replace(".csv", "")
        filepath = os.path.join(PRICE_FEATURES_FOLDER, filename)
        df = pd.read_csv(filepath, parse_dates=["date"])
        df["ticker"] = ticker
        all_dfs.append(df)

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"\nLoaded {len(combined)} total price rows across {len(files)} companies.\n")
    return combined


def add_target_variable(df):
    """
    For each row, look FORWARD at the next TARGET_HORIZON_DAYS trading days
    and find the lowest price reached. Turn that into a downside percentage.

    Example: today's close = $100, lowest price in the next 20 days = $82
             -> downside = 18%

    If the price never dropped below today's close, downside = 0%
    (we don't report "negative risk", risk is never below zero).
    """
    print("[STEP 2] Building the target variable (max downside over next "
          f"{TARGET_HORIZON_DAYS} trading days)...\n")

    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    all_targets = []

    for ticker in tqdm(df["ticker"].unique(), desc="Calculating targets", unit="company"):
        ticker_df = df[df["ticker"] == ticker].reset_index(drop=True)
        low_prices = ticker_df["low"].values
        close_prices = ticker_df["close"].values
        n = len(ticker_df)

        targets = np.full(n, np.nan)  # start as "unknown", fill in what we can

        for i in range(n):
            future_window = low_prices[i + 1: i + 1 + TARGET_HORIZON_DAYS]

            # Only calculate if we actually have a FULL 20 days ahead of us
            if len(future_window) == TARGET_HORIZON_DAYS:
                lowest_future_price = future_window.min()
                today_close = close_prices[i]
                downside_pct = (today_close - lowest_future_price) / today_close * 100
                targets[i] = max(0, downside_pct)  # never report negative "risk"

        ticker_df["target_downside_pct"] = targets
        all_targets.append(ticker_df)

    result = pd.concat(all_targets, ignore_index=True)
    print(f"\nDone. Target created (rows near the very end of each company's "
          f"data won't have a target -- expected, since there's no future left to look at).\n")
    return result


def merge_with_news(price_df):
    print("[STEP 3] Merging in news features...\n")

    news_df = pd.read_csv(NEWS_FEATURES_FILE, parse_dates=["Date"])
    news_df = news_df.rename(columns={"Date": "date", "Stock_symbol": "ticker"})

    merged = price_df.merge(news_df, on=["date", "ticker"], how="left")

    # Figure out which columns came from the news side, so we know what to fill in
    news_feature_columns = [col for col in news_df.columns if col not in ["date", "ticker"]]

    before_missing = merged[news_feature_columns].isna().all(axis=1).sum()
    merged[news_feature_columns] = merged[news_feature_columns].fillna(0)

    print(f"{before_missing} rows had no news that day -> filled in as 0 "
          f"(0 articles, neutral/no sentiment).\n")
    return merged


def trim_to_final_range(df):
    print("[STEP 4] Trimming to our final date range "
          f"({FINAL_START_DATE} to {FINAL_END_DATE})...\n")

    before_rows = len(df)
    df = df[(df["date"] >= FINAL_START_DATE) & (df["date"] <= FINAL_END_DATE)]

    # Drop any rows still missing a target (can happen right at the edges)
    df = df.dropna(subset=["target_downside_pct"])

    after_rows = len(df)
    print(f"Rows before trimming: {before_rows}")
    print(f"Rows after trimming (final dataset size): {after_rows}\n")
    return df


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print("=" * 60)
    print(" BUILDING FINAL DATASET")
    print("=" * 60 + "\n")

    price_df = load_all_price_features()
    price_df = add_target_variable(price_df)
    merged_df = merge_with_news(price_df)
    final_df = trim_to_final_range(merged_df)

    final_df = final_df.sort_values(["ticker", "date"]).reset_index(drop=True)
    final_df.to_csv(OUTPUT_FILE, index=False)

    print("=" * 60)
    print(f" DONE. Final dataset saved to: {OUTPUT_FILE}")
    print(f" Shape: {final_df.shape[0]} rows x {final_df.shape[1]} columns")
    print("=" * 60)


if __name__ == "__main__":
    main()
