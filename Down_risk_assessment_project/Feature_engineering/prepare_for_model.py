"""
============================================================
 STEP: PREPROCESSING (part of Feature Engineering stage)
============================================================
Purpose:
    Get our final dataset into a shape the model can actually use.
    This does NOT include scaling numbers yet -- that's a separate,
    later stage (Feature Scaling), done only after this.

    What this script does:

    1. Drop raw price columns (open, high, low, close, adj close, volume)
       - We already extracted everything useful from these into engineered
         features (returns, RSI, momentum, etc). Keeping the raw dollar
         values around could mislead the model into thinking "a $500 stock
         is riskier than a $50 stock" just because of the price tag, which
         isn't a real pattern.

    2. One-hot encode the "ticker" column
       - Neural networks can't read text like "AMD" or "WFC" directly.
       - One-hot encoding creates one new column PER company, filled with
         1 if the row belongs to that company, 0 otherwise. This lets the
         model learn "some companies are naturally riskier" without
         treating company names as meaningless text.

    3. Split into train / validation / test -- chronologically, not randomly
       - Train: earlier years, used to actually teach the model
       - Validation: a middle chunk, used to check progress while tuning
       - Test: the most recent year, used ONLY at the very end to check
         real performance
       - We split by DATE, never randomly, because in real life you can
         only ever train on the past to predict the future -- shuffling
         would let the model accidentally "see the future" during training.

Folder structure (auto-created by this script):
    stock_downside_risk_assessment/
        Dataset_preparation/data/final_dataset.csv   <-- we read from here
        Feature_engineering/                          <-- this script lives here
            prepare_for_model.py
            data/
                model_ready/
                    train.csv
                    val.csv
                    test.csv

Place this script directly inside "Feature_engineering".
============================================================
"""

import os
import pandas as pd

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(BASE_DIR, "..", "Dataset_preparation", "data", "final_dataset.csv")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "data", "model_ready")

# Raw price columns we no longer need as model inputs (already used to build features)
COLUMNS_TO_DROP = ["open", "high", "low", "close", "adj close", "volume"]

# Chronological split points -- everything up to and including these dates
TRAIN_END_DATE = "2020-12-31"
VAL_END_DATE = "2021-12-31"
# anything after VAL_END_DATE (i.e. all of 2022) becomes the test set
# ---------------------------------------------------------------


def drop_raw_price_columns(df):
    print("[STEP 1] Dropping raw price columns (already captured by our features)...\n")
    existing_cols_to_drop = [col for col in COLUMNS_TO_DROP if col in df.columns]
    df = df.drop(columns=existing_cols_to_drop)
    print(f"Dropped: {existing_cols_to_drop}\n")
    return df


def one_hot_encode_ticker(df):
    print("[STEP 2] One-hot encoding the 'ticker' column...\n")
    tickers = sorted(df["ticker"].unique())
    print(f"Found {len(tickers)} companies: {tickers}\n")

    df = pd.get_dummies(df, columns=["ticker"], prefix="ticker")
    return df


def chronological_split(df):
    print("[STEP 3] Splitting into train / validation / test by date...\n")

    df = df.sort_values("date").reset_index(drop=True)

    train_df = df[df["date"] <= TRAIN_END_DATE]
    val_df = df[(df["date"] > TRAIN_END_DATE) & (df["date"] <= VAL_END_DATE)]
    test_df = df[df["date"] > VAL_END_DATE]

    print(f"Train set: {len(train_df)} rows  (up to {TRAIN_END_DATE})")
    print(f"Validation set: {len(val_df)} rows  ({TRAIN_END_DATE} to {VAL_END_DATE})")
    print(f"Test set: {len(test_df)} rows  (after {VAL_END_DATE})\n")

    return train_df, val_df, test_df


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print("=" * 60)
    print(" PREPROCESSING FOR MODEL")
    print("=" * 60 + "\n")

    df = pd.read_csv(INPUT_FILE, parse_dates=["date"])
    print(f"Loaded final dataset: {df.shape[0]} rows x {df.shape[1]} columns\n")

    df = drop_raw_price_columns(df)
    df = one_hot_encode_ticker(df)
    train_df, val_df, test_df = chronological_split(df)

    train_df.to_csv(os.path.join(OUTPUT_FOLDER, "train.csv"), index=False)
    val_df.to_csv(os.path.join(OUTPUT_FOLDER, "val.csv"), index=False)
    test_df.to_csv(os.path.join(OUTPUT_FOLDER, "test.csv"), index=False)

    print("=" * 60)
    print(f" DONE. Files saved in: {OUTPUT_FOLDER}")
    print(f" Final shape per set: {train_df.shape[1]} columns each")
    print("=" * 60)


if __name__ == "__main__":
    main()
