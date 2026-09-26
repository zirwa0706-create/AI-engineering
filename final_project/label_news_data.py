"""
label_news_data.py

STAGE: assign Spike / Crash / Neutral labels. Final step before training.

INPUT:  data/news_with_stock_prices.csv   (from fetch_align_stock_data.py)
        data/raw_prices/{ticker}.csv      (already cached -- no new downloads)

OUTPUT: data/labeled_news_dataset.csv
        adds, for EACH window in CONFIG["windows_to_label"] (day0/day1/day3):
            return_pct_dayN   <- % price move from baseline to that window
            label_dayN        <- "Spike" / "Crash" / "Neutral"
        plus:
            trailing_volatility  <- the stock's own recent volatility used
                                     to judge whether a move was unusual
            label                <- copy of label_<CONFIG["primary_window"]>,
                                     the single column your transformer trains on

--------------------------------------------------------------------------
WHY VOLATILITY-ADJUSTED INSTEAD OF A FIXED % THRESHOLD:

A flat rule like "+/-3% = spike/crash" treats a calm blue-chip and a
naturally jumpy stock identically. A 3% move might be a huge, newsworthy
event for one stock and completely ordinary Tuesday noise for another.

Instead, for every article we ask: "compared to how much this SPECIFIC
stock normally moves day-to-day recently, was this move unusually large?"

    1. Look at this stock's own daily returns for the 20 trading days
       BEFORE the news (never after -- using future data here would leak
       information the model wouldn't have at prediction time).
    2. Measure how much it normally moves (standard deviation of those
       20 returns) -- this is "trailing_volatility".
    3. z-score = (this move) / (normal move size). z=2 means "twice as
       big a move as this stock has recently been making" -- big
       regardless of whether the stock is normally sleepy or wild.
    4. z >= +threshold  -> Spike
       z <= -threshold  -> Crash
       otherwise        -> Neutral

A safety floor also applies: a move under CONFIG["min_abs_return_floor"]
is ALWAYS Neutral, even if the z-score looks large -- this stops a stock
going through an unusually quiet stretch (tiny trailing_volatility) from
having a perfectly ordinary 0.3% wiggle get flagged as a "spike" just
because it's slightly bigger than that stock's recent near-zero noise.
--------------------------------------------------------------------------
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG -- edit here, nowhere else
# ---------------------------------------------------------------------------
CONFIG = {
    "input_csv": Path("data/news_with_stock_prices.csv"),
    "output_csv": Path("data/labeled_news_dataset.csv"),
    "raw_price_cache_dir": Path("data/raw_prices"),   # reused, not re-downloaded

    # Which forward windows to compute a label for. Must match column
    # names already present in the input (day0_close, day1_close, ...).
    "windows_to_label": ["day0", "day1", "day3"],

    # The one window that becomes the official "label" column your
    # transformer will actually train on. The others stay in the output
    # as reference/comparison columns, in case you want to re-check
    # this choice later without re-running anything upstream.
    "primary_window": "day1",

    # How many trailing trading days of a stock's OWN daily returns are
    # used to measure its "normal" volatility before this news.
    "volatility_lookback_days": 20,

    # How many standard deviations away from normal counts as Spike/Crash.
    # Lower = more Spikes/Crashes labeled (less "Neutral"), higher = stricter.
    "z_threshold": 1.0,

    # A move smaller than this (as a plain fraction, 0.01 = 1%) is ALWAYS
    # Neutral, no matter the z-score -- see explanation above.
    "min_abs_return_floor": 0.01,
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("label_news_data")


# ---------------------------------------------------------------------------
# Step 1: per-ticker daily return series, built once from the cached prices
# ---------------------------------------------------------------------------
def load_ticker_returns(ticker: str) -> pd.DataFrame | None:
    """
    Returns a DataFrame indexed by trading-day position (0, 1, 2, ...) with
    columns ['Date', 'Close', 'return'], sorted oldest -> newest, or None
    if no cached price file exists for this ticker.
    """
    cache_path = CONFIG["raw_price_cache_dir"] / f"{ticker}.csv"
    if not cache_path.exists():
        log.warning(f"[{ticker}] no cached price file at {cache_path} -- was Stage 2 run for this ticker?")
        return None

    prices = pd.read_csv(cache_path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    prices["return"] = prices["Close"].pct_change()
    return prices


def trailing_volatility(returns_df: pd.DataFrame, baseline_date, lookback: int) -> float | None:
    """
    Standard deviation of the `lookback` daily returns ending at (and
    including) baseline_date. Returns None if there isn't enough price
    history before baseline_date to fill the full lookback window --
    those rows get dropped rather than silently given a made-up number.
    """
    match = returns_df.index[returns_df["Date"].dt.date == pd.Timestamp(baseline_date).date()]
    if len(match) == 0:
        return None
    idx = match[0]

    window_start = idx - lookback + 1
    if window_start < 1:  # position 0 has no 'return' value (nothing to diff against)
        return None

    window_returns = returns_df["return"].iloc[window_start: idx + 1]
    if window_returns.isna().any() or len(window_returns) < lookback:
        return None

    return float(window_returns.std())


# ---------------------------------------------------------------------------
# Step 2: classify one (return, volatility) pair into Spike / Crash / Neutral
# ---------------------------------------------------------------------------
def classify(return_pct: float, volatility: float | None) -> str | None:
    if volatility is None or volatility == 0:
        return None  # not enough history to judge this fairly -- drop, don't guess

    if abs(return_pct) < CONFIG["min_abs_return_floor"]:
        return "Neutral"

    z_score = return_pct / volatility
    if z_score >= CONFIG["z_threshold"]:
        return "Spike"
    if z_score <= -CONFIG["z_threshold"]:
        return "Crash"
    return "Neutral"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run():
    df = pd.read_csv(CONFIG["input_csv"])
    log.info(f"Loaded {len(df)} aligned articles from {CONFIG['input_csv']}")

    return_cols = {w: f"return_pct_{w}" for w in CONFIG["windows_to_label"]}
    label_cols = {w: f"label_{w}" for w in CONFIG["windows_to_label"]}
    for col in return_cols.values():
        df[col] = np.nan                 # these hold numbers -> float64 is correct
    for col in label_cols.values():
        df[col] = None                   # these hold text ("Spike"/"Crash"/"Neutral") ->
                                          # must NOT be np.nan, which would lock the column
                                          # to float64 and reject string values later
    df["trailing_volatility"] = np.nan

    dropped_no_history = 0

    for ticker, group in df.groupby("ner_ticker"):
        returns_df = load_ticker_returns(ticker)
        if returns_df is None:
            continue

        for row_idx, row in group.iterrows():
            vol = trailing_volatility(returns_df, row["baseline_date"], CONFIG["volatility_lookback_days"])
            df.at[row_idx, "trailing_volatility"] = vol

            if vol is None:
                dropped_no_history += 1
                continue

            for window in CONFIG["windows_to_label"]:
                close_col = f"{window}_close"
                if close_col not in row or pd.isna(row[close_col]):
                    continue
                ret = (row[close_col] - row["baseline_close"]) / row["baseline_close"]
                df.at[row_idx, return_cols[window]] = ret
                df.at[row_idx, label_cols[window]] = classify(ret, vol)

    before = len(df)
    df = df.dropna(subset=[label_cols[CONFIG["primary_window"]]]).copy()
    after = len(df)
    log.info(f"Dropped {before - after} rows lacking enough trailing volatility history "
             f"({dropped_no_history} of those had no volatility computed at all)")

    df["label"] = df[label_cols[CONFIG["primary_window"]]]

    CONFIG["output_csv"].parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CONFIG["output_csv"], index=False)
    log.info(f"Saved {len(df)} labeled articles -> {CONFIG['output_csv']}")

    log.info(f"\nClass balance (primary window = '{CONFIG['primary_window']}'):\n"
              + df["label"].value_counts().to_string())
    log.info("Class balance for the OTHER windows, for comparison:")
    for window in CONFIG["windows_to_label"]:
        if window == CONFIG["primary_window"]:
            continue
        log.info(f"\n--- {window} ---\n" + df[label_cols[window]].value_counts().to_string())


if __name__ == "__main__":
    run()