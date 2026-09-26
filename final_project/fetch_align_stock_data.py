"""
fetch_align_stock_data.py

STAGE: fetch stock prices + align them to news. NOTHING ELSE.

This script does NOT compute % returns and does NOT assign Spike/Crash/
Neutral labels — that is a deliberately separate next step. What this
script produces is a clean table with the actual closing prices needed
to calculate a reaction later, already lined up against each news row.

--------------------------------------------------------------------------
INPUT:  data/ner_news_dataset.csv
        (only rows with ner_status == "matched" and a real ner_ticker
         are usable -- everything else has no confirmed company/ticker
         and is dropped, per the project rule: no ticker, no data point)

OUTPUT: data/news_with_stock_prices.csv
        one row per usable article, with these added columns:
            baseline_date, baseline_close   <- previous trading day's close
            day0_date,     day0_close       <- same/next trading-session close
            day1_date,     day1_close       <- 1 trading day after day0
            day3_date,     day3_close       <- 3 trading days after day0
--------------------------------------------------------------------------

HOW THE DATE ALIGNMENT WORKS (read this before changing anything):

We download each ticker's FULL daily price history ONCE (one API call per
ticker, not per article -- yfinance has no meaningful limit on daily data,
unlike the intraday data we ruled out earlier). Weekends and market
holidays are simply absent from that history. That fact is enough to
answer "what's the next trading day after this news?" without needing a
separate trading-calendar library:

    - If news arrived BEFORE the market closed that day (< 16:00 NY time),
      the market still had a chance to react before its close, so we look
      for the first available trading day ON OR AFTER the news date.
    - If news arrived AFTER the market closed (>= 16:00 NY time), today's
      close is already fixed and can't reflect this news, so we look for
      the first available trading day ON OR AFTER THE NEXT calendar day.

Either way, "first available trading day on/after date X" is found with
a single `searchsorted` call against the ticker's own price index -- if X
falls on a weekend/holiday, searchsorted naturally lands on the next real
trading day, because that's the only kind of day present in the data.
That single rule is what correctly handles pre-market, regular-hours,
after-hours, weekend, AND holiday news, all at once.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from config import COMPANIES

# ---------------------------------------------------------------------------
# CONFIG -- edit here, nowhere else
# ---------------------------------------------------------------------------
CONFIG = {
    "input_csv": Path("data/ner_news_dataset.csv"),
    "output_csv": Path("data/news_with_stock_prices.csv"),
    "raw_price_cache_dir": Path("data/raw_prices"),   # per-ticker cached history, avoids re-downloading

    # Only rows verified by NER are usable -- this enforces "no ticker -> drop"
    "required_ner_status": "matched",

    # Trading-day offsets to capture, relative to the "day0" trading session
    # (the first session that could possibly reflect the news). 0 = same
    # session, 1 = next session, 3 = three sessions later. Add/remove
    # offsets here if you want more candidate windows saved for later.
    "forward_trading_days": [0, 1, 3],

    # Padding around the news date range when downloading price history,
    # so baseline (previous close) and the furthest forward window both
    # have real data available near the edges of your news dataset.
    "history_padding_days_before": 15,
    "history_padding_days_after": 20,

    # A news timestamp at/after this hour (NY time) is treated as
    # after-hours -- i.e. too late for that day's close to reflect it.
    "market_close_hour_ny": 16,
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("fetch_align_stock_data")

TARGET_TICKERS = sorted(set(COMPANIES.values()))


# ---------------------------------------------------------------------------
# Step 1: load only the news rows that have a confirmed ticker
# ---------------------------------------------------------------------------
def load_verified_news(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    before = len(df)
    df = df[df["ner_status"] == CONFIG["required_ner_status"]].copy()
    df = df[df["ner_ticker"].notna() & (df["ner_ticker"].str.strip() != "")]
    df = df[df["ner_ticker"].isin(TARGET_TICKERS)]
    after = len(df)
    log.info(f"Loaded {before} rows -> {after} usable rows after dropping "
              f"unmatched/unverified/out-of-scope tickers ({before - after} dropped)")

    # utc=True first, THEN convert to NY -- your data spans a DST change
    # partway through the year (winter rows are -05:00, summer rows are
    # -04:00), and pandas won't auto-combine "mixed" offsets into one
    # column unless told to normalize through UTC first. Converting back
    # to America/New_York afterwards still gives the correct NY wall-clock
    # time for each row, DST handled automatically.
    df["news_time_ny"] = pd.to_datetime(df["published_new_york"], utc=True).dt.tz_convert("America/New_York")
    df["news_date"] = df["news_time_ny"].dt.date
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 2: download (or load cached) full daily price history, once per ticker
# ---------------------------------------------------------------------------
def fetch_ticker_history(ticker: str, start: str, end: str) -> pd.DataFrame:
    CONFIG["raw_price_cache_dir"].mkdir(parents=True, exist_ok=True)
    cache_path = CONFIG["raw_price_cache_dir"] / f"{ticker}.csv"

    if cache_path.exists():
        prices = pd.read_csv(cache_path, parse_dates=["Date"])
        log.info(f"[{ticker}] loaded {len(prices)} cached daily bars from {cache_path}")
        return prices

    log.info(f"[{ticker}] downloading daily history {start} -> {end}")
    raw = yf.download(ticker, start=start, end=end, interval="1d",
                       auto_adjust=False, progress=False)
    if raw.empty:
        log.warning(f"[{ticker}] yfinance returned no data for this range")
        return pd.DataFrame(columns=["Date", "Close"])

    # Newer yfinance versions return two-level columns like ('Close', 'AAPL')
    # even for a single ticker. Flatten to plain 'Close', 'Open', etc. --
    # without this, prices["Close"] below silently returns a one-column
    # table instead of a flat list of numbers, which is what caused the
    # "only 0-dimensional arrays can be converted to Python scalars" crash.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]]
    raw.to_csv(cache_path, index=False)
    log.info(f"[{ticker}] downloaded {len(raw)} daily bars -> cached at {cache_path}")
    return raw


# ---------------------------------------------------------------------------
# Step 3: align one article to the correct trading-day closes
# ---------------------------------------------------------------------------
def align_article_to_prices(news_date, news_time_ny, trading_dates: np.ndarray, closes: np.ndarray) -> dict:
    """
    Returns a dict of baseline/day0/day1/day3 dates+closes for one article,
    or a dict with a 'skip_reason' key if there isn't enough history around
    it to compute all requested windows.
    """
    news_date_ts = pd.Timestamp(news_date)

    # after-hours -> the earliest this news could be reflected is the NEXT
    # calendar day's session; otherwise the same calendar day still counts
    if news_time_ny.hour >= CONFIG["market_close_hour_ny"]:
        search_from = news_date_ts + pd.Timedelta(days=1)
    else:
        search_from = news_date_ts

    day0_idx = int(np.searchsorted(trading_dates, search_from.to_datetime64(), side="left"))

    if day0_idx >= len(trading_dates):
        return {"skip_reason": "no_trading_day_on_or_after_news"}
    if day0_idx - 1 < 0:
        return {"skip_reason": "no_prior_trading_day_for_baseline"}

    max_offset = max(CONFIG["forward_trading_days"])
    if day0_idx + max_offset >= len(trading_dates):
        return {"skip_reason": "insufficient_future_price_history"}

    result = {
        "baseline_date": pd.Timestamp(trading_dates[day0_idx - 1]).date(),
        "baseline_close": float(closes[day0_idx - 1]),
    }
    for offset in CONFIG["forward_trading_days"]:
        idx = day0_idx + offset
        result[f"day{offset}_date"] = pd.Timestamp(trading_dates[idx]).date()
        result[f"day{offset}_close"] = float(closes[idx])

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run():
    news = load_verified_news(CONFIG["input_csv"])
    if news.empty:
        log.warning("No usable news rows found -- nothing to align.")
        return

    start = (news["news_time_ny"].min() - pd.Timedelta(days=CONFIG["history_padding_days_before"])).strftime("%Y-%m-%d")
    end = (news["news_time_ny"].max() + pd.Timedelta(days=CONFIG["history_padding_days_after"])).strftime("%Y-%m-%d")
    log.info(f"Price history window (with padding): {start} -> {end}")

    aligned_rows = []
    skip_counts: dict[str, int] = {}

    for ticker in TARGET_TICKERS:
        ticker_news = news[news["ner_ticker"] == ticker]
        if ticker_news.empty:
            continue

        prices = fetch_ticker_history(ticker, start, end)
        if prices.empty:
            log.warning(f"[{ticker}] skipping {len(ticker_news)} articles -- no price data available")
            skip_counts["no_price_data_for_ticker"] = skip_counts.get("no_price_data_for_ticker", 0) + len(ticker_news)
            continue

        trading_dates = prices["Date"].values          # sorted ascending by yfinance
        closes = prices["Close"].values

        for _, row in ticker_news.iterrows():
            alignment = align_article_to_prices(row["news_date"], row["news_time_ny"], trading_dates, closes)

            if "skip_reason" in alignment:
                skip_counts[alignment["skip_reason"]] = skip_counts.get(alignment["skip_reason"], 0) + 1
                continue

            merged = row.to_dict()
            merged.update(alignment)
            aligned_rows.append(merged)

    if not aligned_rows:
        log.warning("Nothing could be aligned -- check date ranges and ticker coverage.")
        return

    final_df = pd.DataFrame(aligned_rows)
    CONFIG["output_csv"].parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(CONFIG["output_csv"], index=False)

    log.info(f"Saved {len(final_df)} aligned articles -> {CONFIG['output_csv']}")
    if skip_counts:
        log.info(f"Dropped rows by reason: {skip_counts}")
    log.info("Per-ticker aligned counts:\n" + final_df["ner_ticker"].value_counts().to_string())


if __name__ == "__main__":
    run()