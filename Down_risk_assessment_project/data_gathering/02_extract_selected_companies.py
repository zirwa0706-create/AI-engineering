"""
============================================================
 STEP: EXTRACT SELECTED COMPANIES
============================================================
Purpose:
    We only want to keep data for our chosen 20 companies, not all 7000+.
    This script:
        1. Copies just their PRICE files into data/filtered/price/
        2. Filters the huge NEWS file down to just their rows,
           and saves it as one smaller file: data/filtered/news/news_filtered.csv

    This makes your machine much faster to work with going forward,
    since we stop touching the giant raw files after this step.

Folder structure (matches your project):
    Data_gathering/
        extract_selected_companies.py   <-- this file
        data/
            raw/
                price/                   <-- original, all companies
                news/nasdaq_exteral_data.csv  <-- original, all companies
            filtered/                    <-- NEW, created by this script
                price/                   <-- only our 20 companies
                news/news_filtered.csv   <-- only our 20 companies

After this runs successfully, you can safely delete the "raw" folder
to free up disk space (we won't need it again).
============================================================
"""

import os
import shutil
import time
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_PRICE_FOLDER = os.path.join(BASE_DIR, "data", "raw", "price")
RAW_NEWS_FILE = os.path.join(BASE_DIR, "data", "raw", "news", "nasdaq_exteral_data.csv")

FILTERED_PRICE_FOLDER = os.path.join(BASE_DIR, "data", "filtered", "price")
FILTERED_NEWS_FILE = os.path.join(BASE_DIR, "data", "filtered", "news", "news_filtered.csv")

# Our chosen 20 companies, picked from the overlap report
TICKERS = [
    "INTC", "AMD", "QCOM", "GOOG", "MU",       # Tech / Semiconductors
    "WFC", "GS", "MS", "C",                    # Finance
    "WMT", "WBA", "KO", "DIS",                 # Retail / Consumer
    "GILD", "MRK",                             # Healthcare
    "CVX", "GE", "FDX",                        # Energy / Industrial
    "T", "CMCSA",                              # Telecom
]

# We keep a little buffer past our target end year (2022) because our
# 20-day-forward target needs some days INTO 2023 to calculate correctly.
NEWS_START_DATE = "2015-01-01"
NEWS_END_DATE = "2023-02-15"

CHUNK_SIZE = 500_000
# ---------------------------------------------------------------


def extract_price_files():
    print("\n[STEP 1] Copying price files for our chosen companies...\n")
    os.makedirs(FILTERED_PRICE_FOLDER, exist_ok=True)

    copied = 0
    for ticker in tqdm(TICKERS, desc="Copying price files", unit="company"):
        src = os.path.join(RAW_PRICE_FOLDER, f"{ticker}.csv")
        dst = os.path.join(FILTERED_PRICE_FOLDER, f"{ticker}.csv")
        if os.path.exists(src):
            shutil.copy2(src, dst)
            copied += 1
        else:
            tqdm.write(f"  [warning] price file not found for {ticker}")

    print(f"\nDone. Copied {copied}/{len(TICKERS)} price files to {FILTERED_PRICE_FOLDER}")


def count_total_news_rows():
    """Same quick trick as before, just to drive an accurate-ish progress bar."""
    print("\n[STEP 2] Quickly scanning news file size for progress tracking...\n")
    total_lines = 0
    read_chunk_bytes = 1024 * 1024 * 10
    file_size = os.path.getsize(RAW_NEWS_FILE)

    with open(RAW_NEWS_FILE, "rb") as f, tqdm(total=file_size, unit="B", unit_scale=True, desc="Scanning file size") as pbar:
        while True:
            data = f.read(read_chunk_bytes)
            if not data:
                break
            total_lines += data.count(b"\n")
            pbar.update(len(data))

    return total_lines


def extract_news_rows(total_rows_estimate):
    print("\n[STEP 3] Filtering news data down to our chosen companies (the big step, please be patient)...\n")
    os.makedirs(os.path.dirname(FILTERED_NEWS_FILE), exist_ok=True)

    total_chunks_estimate = max(1, total_rows_estimate // CHUNK_SIZE)
    first_chunk_written = False
    total_rows_kept = 0

    # No usecols here on purpose (avoids the pandas bug we hit earlier)
    reader = pd.read_csv(
        RAW_NEWS_FILE,
        chunksize=CHUNK_SIZE,
        on_bad_lines="skip",
        dtype=str,
    )

    for chunk in tqdm(reader, total=total_chunks_estimate, desc="Filtering news chunks", unit="chunk"):
        chunk["Date"] = pd.to_datetime(chunk["Date"], errors="coerce")

        mask = (
            chunk["Stock_symbol"].isin(TICKERS)
            & (chunk["Date"] >= NEWS_START_DATE)
            & (chunk["Date"] <= NEWS_END_DATE)
        )
        filtered_chunk = chunk[mask]

        if len(filtered_chunk) > 0:
            filtered_chunk.to_csv(
                FILTERED_NEWS_FILE,
                mode="a",  # append, since we go chunk by chunk
                header=not first_chunk_written,  # only write header once
                index=False,
            )
            first_chunk_written = True
            total_rows_kept += len(filtered_chunk)

    print(f"\nDone. Kept {total_rows_kept:,} news rows out of ~{total_rows_estimate:,} total.")
    print(f"Saved to: {FILTERED_NEWS_FILE}")


def main():
    start_time = time.time()

    print("=" * 60)
    print(" EXTRACTING SELECTED COMPANIES (price + news)")
    print("=" * 60)

    extract_price_files()
    total_rows_estimate = count_total_news_rows()
    extract_news_rows(total_rows_estimate)

    elapsed_minutes = (time.time() - start_time) / 60
    print("\n" + "=" * 60)
    print(f" ALL DONE in {elapsed_minutes:.1f} minutes.")
    print(" You can now safely delete the 'data/raw' folder to free up space,")
    print(" since everything we need going forward is in 'data/filtered'.")
    print("=" * 60)


if __name__ == "__main__":
    main()
