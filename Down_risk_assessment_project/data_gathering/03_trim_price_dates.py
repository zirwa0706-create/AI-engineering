"""
============================================================
 STEP: TRIM PRICE DATA TO OUR DATE RANGE
============================================================
Purpose:
    Our price files currently contain FULL company history (some going
    back to the 1960s-1990s). We only need roughly 2015-2022.

    But we keep a small BUFFER on both ends:
        - Extra days BEFORE 2015-01-01: needed so things like moving
          averages / RSI can be calculated correctly for the earliest rows
          (they look backwards at past days).
        - Extra days AFTER 2022-12-31: needed so our target (max drop
          over the NEXT 20 trading days) can be calculated correctly
          for the last rows too (it looks forward at future days).

    Later, once features + target are built, we'll trim the FINAL
    dataset strictly to 2015-2022. This step just avoids losing accuracy
    at the edges of our data.

This script overwrites the files in data/filtered/price/ directly.
============================================================
"""

import os
import pandas as pd
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILTERED_PRICE_FOLDER = os.path.join(BASE_DIR, "data", "filtered", "price")

# Buffer explained above. ~6 months before, ~2 months after.
PRICE_START_DATE = "2014-07-01"
PRICE_END_DATE = "2023-02-15"


def main():
    files = [f for f in os.listdir(FILTERED_PRICE_FOLDER) if f.endswith(".csv")]
    print(f"Trimming {len(files)} price files to range {PRICE_START_DATE} to {PRICE_END_DATE}...\n")

    for filename in tqdm(files, desc="Trimming price files", unit="file"):
        filepath = os.path.join(FILTERED_PRICE_FOLDER, filename)
        df = pd.read_csv(filepath, parse_dates=["date"])

        before_rows = len(df)
        df = df[(df["date"] >= PRICE_START_DATE) & (df["date"] <= PRICE_END_DATE)]
        after_rows = len(df)

        df.to_csv(filepath, index=False)
        tqdm.write(f"  {filename}: {before_rows} rows -> {after_rows} rows")

    print("\nDone. All price files now trimmed to our target range (with buffer).")


if __name__ == "__main__":
    main()
