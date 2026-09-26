"""
============================================================
 STEP: FEATURE SCALING
============================================================
Purpose:
    Put all our numeric features on the same scale, so the neural
    network can learn efficiently. Right now our features have very
    different ranges (RSI: 0-100, sentiment: -1 to 1, ratios: ~1.0),
    and that imbalance can slow down or confuse training.

    We use "standardization": transform each feature so it has an
    average of 0 and a spread (standard deviation) of 1.

    THREE IMPORTANT RULES:

    1. We do NOT scale the target column (target_downside_pct).
       We want the model to predict a real, meaningful percentage,
       not some scaled/transformed number.

    2. We do NOT scale the one-hot ticker columns (ticker_AMD, ticker_C, ...).
       They're already just 0s and 1s -- scaling them would break that.

    3. We learn the scaling ONLY from the training set, then apply that
       exact same scaling to validation and test. If we let validation/test
       data influence the scaling, we'd be leaking future information into
       training -- a classic and serious mistake called "data leakage".
       (Real life works the same way: when predicting the future, you can
       only ever use patterns learned from the past.)

    We also SAVE the scaler itself (as a .pkl file) so that later, during
    deployment, we can apply the exact same scaling to brand new data.

Folder structure (auto-created by this script):
    stock_downside_risk_assessment/
        Feature_engineering/data/model_ready/{train,val,test}.csv  <-- read from here
        Feature_scaling/                                            <-- this script lives here
            scale_features.py
            data/
                scaled/
                    train_scaled.csv
                    val_scaled.csv
                    test_scaled.csv
                scaler.pkl          <-- the saved scaling "recipe"

Place this script directly inside a NEW folder called "Feature_scaling".
============================================================
"""

import os
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_READY_FOLDER = os.path.join(BASE_DIR, "..", "Feature_engineering", "data", "model_ready")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "data", "scaled")
SCALER_FILE = os.path.join(BASE_DIR, "data", "scaler.pkl")

# Columns that should NEVER be scaled
COLUMNS_TO_NOT_SCALE = ["date", "target_downside_pct"]
# ---------------------------------------------------------------


def clean_infinite_values(df, columns_to_scale):
    """
    Some ratio-based features (like volume_ratio or volume_change) can
    accidentally divide by zero if a day had zero recorded volume -- this
    creates "infinity" values, which the scaler can't handle.
    We replace any infinity with NaN, then fill it with 0, meaning
    "treat this as no meaningful change" -- a safe, honest default.
    """
    import numpy as np

    inf_count = np.isinf(df[columns_to_scale]).sum().sum()
    if inf_count > 0:
        print(f"  Found {inf_count} infinite values -- cleaning them up.")

    df[columns_to_scale] = df[columns_to_scale].replace([np.inf, -np.inf], np.nan)

    nan_count = df[columns_to_scale].isna().sum().sum()
    if nan_count > 0:
        print(f"  Found {nan_count} missing values -- filling with 0.")
    df[columns_to_scale] = df[columns_to_scale].fillna(0)

    return df


def get_columns_to_scale(df):
    """
    Figures out which columns are actual numeric features to scale.
    Excludes: date, target, and any one-hot ticker_* columns.
    """
    ticker_columns = [col for col in df.columns if col.startswith("ticker_")]
    exclude = set(COLUMNS_TO_NOT_SCALE + ticker_columns)
    columns_to_scale = [col for col in df.columns if col not in exclude]
    return columns_to_scale


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print("=" * 60)
    print(" FEATURE SCALING")
    print("=" * 60 + "\n")

    print("Loading train / validation / test sets...\n")
    train_df = pd.read_csv(os.path.join(MODEL_READY_FOLDER, "train.csv"), parse_dates=["date"])
    val_df = pd.read_csv(os.path.join(MODEL_READY_FOLDER, "val.csv"), parse_dates=["date"])
    test_df = pd.read_csv(os.path.join(MODEL_READY_FOLDER, "test.csv"), parse_dates=["date"])

    columns_to_scale = get_columns_to_scale(train_df)
    print(f"Scaling {len(columns_to_scale)} numeric feature columns.")
    print(f"NOT scaling: date, target_downside_pct, and all ticker_* columns.\n")

    print("Cleaning up any infinite/missing values before scaling...\n")
    print("Train set:")
    train_df = clean_infinite_values(train_df, columns_to_scale)
    print("Validation set:")
    val_df = clean_infinite_values(val_df, columns_to_scale)
    print("Test set:")
    test_df = clean_infinite_values(test_df, columns_to_scale)
    print()

    # --- Learn the scaling ONLY from training data ---
    print("[STEP 1] Learning the scaling recipe from the TRAINING set only...\n")
    scaler = StandardScaler()
    scaler.fit(train_df[columns_to_scale])

    # --- Apply that same recipe to all three sets ---
    print("[STEP 2] Applying the same scaling to train, validation, and test...\n")
    train_df[columns_to_scale] = scaler.transform(train_df[columns_to_scale])
    val_df[columns_to_scale] = scaler.transform(val_df[columns_to_scale])
    test_df[columns_to_scale] = scaler.transform(test_df[columns_to_scale])

    # --- Save everything ---
    train_df.to_csv(os.path.join(OUTPUT_FOLDER, "train_scaled.csv"), index=False)
    val_df.to_csv(os.path.join(OUTPUT_FOLDER, "val_scaled.csv"), index=False)
    test_df.to_csv(os.path.join(OUTPUT_FOLDER, "test_scaled.csv"), index=False)

    joblib.dump(scaler, SCALER_FILE)

    print("=" * 60)
    print(" DONE.")
    print(f" Scaled files saved in: {OUTPUT_FOLDER}")
    print(f" Scaler saved to: {SCALER_FILE}")
    print(" (We'll need this saved scaler again later, during deployment,")
    print("  to correctly scale any brand new data the same way.)")
    print("=" * 60)


if __name__ == "__main__":
    main()
