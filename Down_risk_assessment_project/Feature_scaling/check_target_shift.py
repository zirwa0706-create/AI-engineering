"""
Quick diagnostic (no TensorFlow needed) -- checks whether the target
variable's distribution is meaningfully different between train, validation,
and test sets. If test looks very different from train, that's a real,
legitimate reason our model struggled -- it never saw patterns like this.

Run locally with just: python check_target_shift.py
"""

import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCALED_FOLDER = os.path.join(BASE_DIR, "..", "Feature_scaling", "data", "scaled")

train_df = pd.read_csv(os.path.join(SCALED_FOLDER, "train_scaled.csv"))
val_df = pd.read_csv(os.path.join(SCALED_FOLDER, "val_scaled.csv"))
test_df = pd.read_csv(os.path.join(SCALED_FOLDER, "test_scaled.csv"))

for name, df in [("TRAIN (2015-2020)", train_df), ("VALIDATION (2021)", val_df), ("TEST (2022)", test_df)]:
    t = df["target_downside_pct"]
    print(f"{name}:")
    print(f"  mean = {t.mean():.2f}%, median = {t.median():.2f}%, std = {t.std():.2f}, max = {t.max():.2f}%")
    print(f"  % of rows with >15% downside (High risk): {(t > 15).mean() * 100:.1f}%\n")
