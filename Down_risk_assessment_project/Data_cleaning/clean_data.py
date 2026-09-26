"""
============================================================
 STEP: DATA CLEANING
============================================================
Purpose:
    Clean both PRICE and NEWS data so they're ready for feature engineering.

    PRICE cleaning:
        - Remove duplicate dates (keep first)
        - Sort by date
        - Check and handle missing values

    NEWS cleaning:
        - Keep only the columns we actually need
        - Fix the date (remove the time/timezone part, just keep the date)
        - Remove duplicate articles
        - Drop rows with missing/empty summary text

Folder structure (this script creates the Data_cleaning folder automatically):

    stock_downside_risk_assessment/
        Data_gathering/
            data/filtered/price/...
            data/filtered/news/news_filtered.csv
        Data_cleaning/                      <-- created automatically by this script
            clean_data.py                   <-- THIS FILE goes in stock_downside_risk_assessment/, not inside Data_cleaning
            data/
                cleaned/
                    price/
                    news/news_cleaned.csv

IMPORTANT: place this script directly inside your main
"stock_downside_risk_assessment" folder (same level as Data_gathering),
NOT inside Data_gathering itself.
============================================================
"""

import os
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Where our previous step's output lives
RAW_FILTERED_PRICE_FOLDER = os.path.join(BASE_DIR, "Data_gathering", "data", "filtered", "price")
RAW_FILTERED_NEWS_FILE = os.path.join(BASE_DIR, "Data_gathering", "data", "filtered", "news", "news_filtered.csv")

# Where this step's clean output will go (created automatically)
CLEANING_DIR = os.path.join(BASE_DIR, "Data_cleaning")
CLEANED_PRICE_FOLDER = os.path.join(CLEANING_DIR, "data", "cleaned", "price")
CLEANED_NEWS_FILE = os.path.join(CLEANING_DIR, "data", "cleaned", "news", "news_cleaned.csv")

# Columns we actually want to keep from the news file (the rest we drop)
NEWS_COLUMNS_TO_KEEP = ["Date", "Stock_symbol", "Article_title", "Textrank_summary"]
# ---------------------------------------------------------------


def make_folders():
    """Creates all the folders we need, if they don't already exist."""
    os.makedirs(CLEANED_PRICE_FOLDER, exist_ok=True)
    os.makedirs(os.path.dirname(CLEANED_NEWS_FILE), exist_ok=True)
    print(f"Folders ready under: {CLEANING_DIR}\n")


def clean_price_data():
    print("[STEP 1] Cleaning price data...\n")
    files = [f for f in os.listdir(RAW_FILTERED_PRICE_FOLDER) if f.endswith(".csv")]

    for filename in tqdm(files, desc="Cleaning price files", unit="file"):
        filepath = os.path.join(RAW_FILTERED_PRICE_FOLDER, filename)
        df = pd.read_csv(filepath, parse_dates=["date"])

        before_rows = len(df)

        # Remove duplicate dates, keep the first one found
        df = df.drop_duplicates(subset="date", keep="first")

        # Sort so dates are in proper time order (important for time-series!)
        df = df.sort_values("date").reset_index(drop=True)

        # Check for missing values in important columns
        missing_counts = df[["open", "high", "low", "close", "adj close", "volume"]].isna().sum().sum()
        if missing_counts > 0:
            # Forward-fill: if a value is missing, use the previous day's value.
            # This is a common, safe approach for short gaps in daily price data.
            df = df.fillna(method="ffill")

        after_rows = len(df)

        out_path = os.path.join(CLEANED_PRICE_FOLDER, filename)
        df.to_csv(out_path, index=False)

        tqdm.write(f"  {filename}: {before_rows} -> {after_rows} rows (missing values fixed: {missing_counts})")

    print("\nDone cleaning price data.\n")


def clean_news_data():
    print("[STEP 2] Cleaning news data...\n")

    df = pd.read_csv(RAW_FILTERED_NEWS_FILE, dtype=str)
    before_rows = len(df)

    # Keep only the columns we need
    df = df[NEWS_COLUMNS_TO_KEEP]

    # Fix the date: strip out the time and timezone, just keep the plain date
    # e.g. "2023-02-15 00:00:00+00:00" -> "2023-02-15"
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.date

    # Drop rows where the date failed to parse (would show up as missing/NaT)
    df = df.dropna(subset=["Date"])

    # Drop rows with no summary text (nothing useful for us to analyze)
    df = df.dropna(subset=["Textrank_summary"])
    df = df[df["Textrank_summary"].str.strip() != ""]

    # Remove duplicate articles (same title + same company + same date)
    df = df.drop_duplicates(subset=["Date", "Stock_symbol", "Article_title"], keep="first")

    after_rows = len(df)

    df.to_csv(CLEANED_NEWS_FILE, index=False)

    print(f"  News rows: {before_rows} -> {after_rows} (removed duplicates/empty rows)")
    print(f"\nDone. Cleaned news saved to: {CLEANED_NEWS_FILE}\n")


def main():
    print("=" * 60)
    print(" DATA CLEANING")
    print("=" * 60 + "\n")

    make_folders()
    clean_price_data()
    clean_news_data()

    print("=" * 60)
    print(" ALL DONE. Cleaned data is ready in the Data_cleaning folder.")
    print("=" * 60)


if __name__ == "__main__":
    main()
