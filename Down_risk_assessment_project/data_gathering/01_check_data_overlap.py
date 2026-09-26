"""
============================================================
 STEP: DATA OVERLAP CHECK
============================================================
Purpose:
    We have two separate data sources:
        1. PRICE data  -> one CSV file per company (date, open, high, low, close, adj close, volume)
        2. NEWS data   -> one giant CSV file with ALL companies mixed together
                          (Date, Article_title, Stock_symbol, Url, Publisher, ...)

    This script checks, for every company:
        - What years of PRICE data we have
        - How many NEWS articles we have (within our chosen years)

    Then it combines both into one report, so we can pick companies
    that have BOTH good price history AND good news coverage.

Folder structure this script expects (already matches your project folders):
    data_gathering/
        check_data_overlap.py   <-- this file
        data/
            raw/
                price/          <-- one CSV per company, e.g. AAPL.csv
                news/
                    nasdaq_exteral_data.csv   <-- the big combined news file

Output:
    data_overlap_report.csv  -> saved in the same folder as this script
============================================================
"""

import os
import time
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
# This automatically finds the folder this script is sitting in,
# so it works no matter what drive letter or username you have.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PRICE_FOLDER = os.path.join(BASE_DIR, "data", "raw", "price")
NEWS_FILE = os.path.join(BASE_DIR, "data", "raw", "news", "nasdaq_exteral_data.csv")

START_YEAR = 2015
END_YEAR = 2022

CHUNK_SIZE = 500_000  # how many news rows we read into memory at a time
# ---------------------------------------------------------------


def check_price_data():
    """
    Goes through every company's price file.
    For each one, records: first year, last year, and total number of rows.
    """
    print("\n[STEP 1] Scanning PRICE data files...\n")

    price_info = {}
    files = [f for f in os.listdir(PRICE_FOLDER) if f.endswith(".csv")]

    # tqdm wraps our loop and automatically prints a progress bar with % done
    for filename in tqdm(files, desc="Reading price files", unit="file"):
        ticker = filename.replace(".csv", "")
        filepath = os.path.join(PRICE_FOLDER, filename)
        try:
            df = pd.read_csv(filepath, usecols=["date"], parse_dates=["date"])
            min_year = df["date"].dt.year.min()
            max_year = df["date"].dt.year.max()
            price_info[ticker] = (min_year, max_year, len(df))
        except Exception as e:
            tqdm.write(f"  [skipped] {ticker}: {e}")

    print(f"\nDone. Found usable price data for {len(price_info)} companies.")
    return price_info


def count_total_news_rows():
    """
    Quickly counts how many total rows are in the giant news file,
    WITHOUT fully loading/parsing it (just counting line breaks).
    This is only so we can show an accurate progress bar in the next step.
    """
    print("\n[STEP 2] Counting total rows in the news file (quick pass, just for progress tracking)...\n")

    total_lines = 0
    read_chunk_bytes = 1024 * 1024 * 10  # read 10 MB of raw bytes at a time

    file_size = os.path.getsize(NEWS_FILE)
    with open(NEWS_FILE, "rb") as f, tqdm(total=file_size, unit="B", unit_scale=True, desc="Scanning file size") as pbar:
        while True:
            data = f.read(read_chunk_bytes)
            if not data:
                break
            total_lines += data.count(b"\n")
            pbar.update(len(data))

    print(f"\nTotal rows in news file (approx): {total_lines:,}")
    return total_lines


def check_news_data(total_rows_estimate):
    """
    Reads the big news file in chunks (so we don't run out of memory).
    Counts how many news rows exist per company, only within our target years.
    """
    print("\n[STEP 3] Scanning NEWS data (this is the big one, please be patient)...\n")

    news_counts = {}
    total_chunks_estimate = max(1, total_rows_estimate // CHUNK_SIZE)

    # NOTE: we intentionally do NOT use usecols here.
    # Pandas has a known bug where usecols + on_bad_lines="skip" together
    # can crash on messy real-world files (like this one). So instead we
    # read every column per chunk, then immediately keep only the 2 we need.
    reader = pd.read_csv(
        NEWS_FILE,
        chunksize=CHUNK_SIZE,
        on_bad_lines="skip",
        dtype=str,
    )

    for chunk in tqdm(reader, total=total_chunks_estimate, desc="Processing news chunks", unit="chunk"):
        chunk = chunk[["Date", "Stock_symbol"]]
        chunk["Date"] = pd.to_datetime(chunk["Date"], errors="coerce")
        chunk = chunk.dropna(subset=["Date"])
        chunk = chunk[(chunk["Date"].dt.year >= START_YEAR) & (chunk["Date"].dt.year <= END_YEAR)]

        counts = chunk["Stock_symbol"].value_counts()
        for ticker, count in counts.items():
            news_counts[ticker] = news_counts.get(ticker, 0) + count

    print(f"\nDone. Found news coverage for {len(news_counts)} companies (within {START_YEAR}-{END_YEAR}).")
    return news_counts


def main():
    start_time = time.time()

    print("=" * 60)
    print(" DATA OVERLAP CHECK — Price vs News availability")
    print("=" * 60)

    price_info = check_price_data()
    total_rows_estimate = count_total_news_rows()
    news_counts = check_news_data(total_rows_estimate)

    print("\n[STEP 4] Combining results...\n")

    results = []
    for ticker, (min_year, max_year, num_rows) in price_info.items():
        news_row_count = news_counts.get(ticker, 0)
        results.append((ticker, min_year, max_year, num_rows, news_row_count))

    # Best candidates (most news coverage) shown first
    results.sort(key=lambda x: x[4], reverse=True)

    print(f"{'Ticker':10} | {'Price years':15} | {'Price rows':10} | {'News rows (' + str(START_YEAR) + '-' + str(END_YEAR) + ')'}")
    print("-" * 70)
    for ticker, min_year, max_year, num_rows, news_row_count in results[:25]:
        print(f"{ticker:10} | {min_year}-{max_year:<10} | {num_rows:<10} | {news_row_count}")

    out_df = pd.DataFrame(
        results,
        columns=["ticker", "price_start_year", "price_end_year", "price_rows", "news_rows_target_years"],
    )
    out_path = os.path.join(BASE_DIR, "data_overlap_report.csv")
    out_df.to_csv(out_path, index=False)

    elapsed_minutes = (time.time() - start_time) / 60
    print("\n" + "=" * 60)
    print(f" DONE in {elapsed_minutes:.1f} minutes.")
    print(f" Full report saved to: {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()