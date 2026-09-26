"""
============================================================
 STEP: MARKET (PRICE) FEATURE ENGINEERING
============================================================
Purpose:
    Turn raw price data (open, high, low, close, volume) into
    meaningful signals a model can actually learn from.

    Below is a plain-English explanation of every feature we create:

    - daily_return:
        How much the price changed from yesterday to today, in %.
        e.g. +2% means the stock went up 2% today.

    - volatility_10 / volatility_20:
        How "jumpy" the stock has been over the last 10 / 20 days.
        Calculated as the standard deviation of daily returns.
        High number = wild swings. Low number = calm, stable stock.

    - momentum_10 / momentum_20:
        Is the stock trending up or down lately, and how strongly?
        Calculated as: (today's price - price N days ago) / price N days ago.

    - drawdown:
        How far the price has fallen from its recent highest point.
        e.g. if the stock hit $100 recently and is now $85, drawdown = -15%.

    - price_range:
        How much the price moved within a single day (high vs low),
        as a % of the closing price. Shows daily "choppiness".

    - ma_10 / ma_50 (Moving Averages):
        The average closing price over the last 10 / 50 days.
        Smooths out daily noise so we can see the underlying trend.

    - price_to_ma10 / price_to_ma50:
        Is today's price above or below its recent average?
        A value > 1 means price is above the average (possibly overbought),
        < 1 means price is below the average (possibly oversold).

    - rsi_14 (Relative Strength Index):
        A classic 0-100 indicator. Above 70 = stock may be "overbought"
        (risk of pulling back). Below 30 = "oversold" (risk of bouncing up).

    - volume_change:
        How much trading volume changed vs yesterday, in %.
        Sudden spikes often signal something important happened.

    - volume_ratio:
        Today's volume compared to the recent 20-day average volume.
        A ratio > 1 means today had unusually high trading activity.

Folder structure (auto-created by this script):
    stock_downside_risk_assessment/
        Data_cleaning/data/cleaned/price/...      <-- we read from here
        Feature_engineering/                       <-- this script lives here
            price_features.py
            data/
                price_features/...                <-- we write here (auto-created)

Place this script directly inside "Feature_engineering", next to
"Data_gathering" and "Data_cleaning".
============================================================
"""

import os
import pandas as pd
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------
# SETTINGS -- change these numbers to experiment with different windows
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_PRICE_FOLDER = os.path.join(BASE_DIR, "..", "Data_cleaning", "data", "cleaned", "price")
OUTPUT_PRICE_FOLDER = os.path.join(BASE_DIR, "data", "price_features")

VOLATILITY_WINDOWS = [10, 20]      # in trading days
MOMENTUM_WINDOWS = [10, 20]        # in trading days
MOVING_AVERAGE_WINDOWS = [10, 50]  # in trading days
DRAWDOWN_WINDOW = 60               # look back this many days for the recent high
RSI_WINDOW = 14                    # standard RSI setting used across the industry
VOLUME_MA_WINDOW = 20              # for comparing today's volume to "normal"
# ---------------------------------------------------------------


def calculate_rsi(close_prices, window):
    """
    RSI formula, explained simply:
    1. Look at each day's price change (up or down).
    2. Average the "up" days and average the "down" days, over the window.
    3. Compare them: mostly ups -> RSI near 100. Mostly downs -> RSI near 0.
    """
    delta = close_prices.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.rolling(window=window).mean()
    avg_loss = losses.rolling(window=window).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def add_features(df):
    df = df.sort_values("date").reset_index(drop=True)

    # --- Daily return ---
    df["daily_return"] = df["close"].pct_change()

    # --- Volatility (how jumpy the stock has been) ---
    for window in VOLATILITY_WINDOWS:
        df[f"volatility_{window}"] = df["daily_return"].rolling(window=window).std()

    # --- Momentum (trending up or down?) ---
    for window in MOMENTUM_WINDOWS:
        df[f"momentum_{window}"] = df["close"].pct_change(periods=window)

    # --- Drawdown (fall from recent high) ---
    rolling_max = df["close"].rolling(window=DRAWDOWN_WINDOW, min_periods=1).max()
    df["drawdown"] = (df["close"] - rolling_max) / rolling_max

    # --- Price range within the day ---
    df["price_range"] = (df["high"] - df["low"]) / df["close"]

    # --- Moving averages + price relative to them ---
    for window in MOVING_AVERAGE_WINDOWS:
        df[f"ma_{window}"] = df["close"].rolling(window=window).mean()
        df[f"price_to_ma{window}"] = df["close"] / df[f"ma_{window}"]

    # --- RSI ---
    df[f"rsi_{RSI_WINDOW}"] = calculate_rsi(df["close"], RSI_WINDOW)

    # --- Volume features ---
    df["volume_change"] = df["volume"].pct_change()
    volume_ma = df["volume"].rolling(window=VOLUME_MA_WINDOW).mean()
    df["volume_ratio"] = df["volume"] / volume_ma

    return df


def main():
    os.makedirs(OUTPUT_PRICE_FOLDER, exist_ok=True)

    files = [f for f in os.listdir(INPUT_PRICE_FOLDER) if f.endswith(".csv")]
    print(f"Building market features for {len(files)} companies...\n")

    for filename in tqdm(files, desc="Building features", unit="company"):
        filepath = os.path.join(INPUT_PRICE_FOLDER, filename)
        df = pd.read_csv(filepath, parse_dates=["date"])

        df = add_features(df)

        out_path = os.path.join(OUTPUT_PRICE_FOLDER, filename)
        df.to_csv(out_path, index=False)

        # Let's report how many rows still have missing feature values
        # (expected near the very start of the file, since indicators need history)
        missing_rows = df.isna().any(axis=1).sum()
        tqdm.write(f"  {filename}: {len(df)} rows, {missing_rows} rows have some missing feature (expected at the start)")

    print(f"\nDone. Market features saved to: {OUTPUT_PRICE_FOLDER}")
    print("Note: rows with missing values (mostly at the very beginning of each file)")
    print("will naturally be excluded later when we trim to our final 2015-2022 range.")


if __name__ == "__main__":
    main()
