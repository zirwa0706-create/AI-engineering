"""Clean the collected stock-news dataset.

Run from the project root:
    python clean_news.py
"""
from pathlib import Path
import re
import pandas as pd

INPUT_FILE = Path("data/news_dataset.csv")
OUTPUT_FILE = Path("data/clean_news_dataset.csv")
REPORT_FILE = Path("data/cleaning_report.txt")
START_DATE = pd.Timestamp("2024-01-01", tz="America/New_York")
END_DATE = pd.Timestamp("2025-12-31 23:59:59", tz="America/New_York")


def normalize_title(title):
    if pd.isna(title):
        return ""
    title = str(title).lower().strip()
    title = re.sub(r"\s*[-|–—]\s*[a-z0-9 .&']+$", "", title)
    title = re.sub(r"https?://\S+", "", title)
    title = re.sub(r"[^\w\s]", " ", title)
    title = re.sub(r"\s+", " ", title)
    return title.strip()


def clean_text(value):
    return "" if pd.isna(value) else str(value).strip()


if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Could not find {INPUT_FILE}. Run this script from the main project folder."
    )

df = pd.read_csv(INPUT_FILE)
original_count = len(df)
required_columns = ["title", "url", "published_utc", "published_new_york"]
missing = [c for c in required_columns if c not in df.columns]
if missing:
    raise ValueError("Missing required columns: " + ", ".join(missing))

for column in ["title", "url", "published_utc", "published_new_york"]:
    df[column] = df[column].apply(clean_text)

before = len(df)
df = df[(df["title"].str.len() > 0) & (df["url"].str.len() > 0)].copy()
removed_missing = before - len(df)

df["published_new_york_dt"] = pd.to_datetime(
    df["published_new_york"], errors="coerce", utc=True
).dt.tz_convert("America/New_York")

before = len(df)
df = df[df["published_new_york_dt"].notna()].copy()
removed_bad_dates = before - len(df)

before = len(df)
df = df[(df["published_new_york_dt"] >= START_DATE) &
        (df["published_new_york_dt"] <= END_DATE)].copy()
removed_outside_range = before - len(df)

df["normalized_title"] = df["title"].apply(normalize_title)
before = len(df)
df = df[df["normalized_title"].str.len() >= 10].copy()
removed_short_titles = before - len(df)

before = len(df)
df = df.drop_duplicates(subset=["url"], keep="first")
removed_duplicate_urls = before - len(df)

before = len(df)
df = df.drop_duplicates(subset=["normalized_title"], keep="first")
removed_duplicate_titles = before - len(df)

df = df.sort_values("published_new_york_dt").reset_index(drop=True)

preferred_columns = [
    "title", "url", "published_raw", "published_utc", "published_new_york",
    "published_date", "source", "company_query", "ticker_query", "query"
]
final_columns = [c for c in preferred_columns if c in df.columns]
df = df[final_columns].copy()

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

lines = [
    "=" * 70,
    "STOCK NEWS CLEANING REPORT",
    "=" * 70,
    "",
    f"Input rows:              {original_count:,}",
    f"Final clean rows:        {len(df):,}",
    f"Total removed:           {original_count - len(df):,}",
    "",
    "REMOVAL BREAKDOWN",
    "-" * 70,
    f"Missing title/URL:       {removed_missing:,}",
    f"Invalid timestamps:      {removed_bad_dates:,}",
    f"Outside date range:      {removed_outside_range:,}",
    f"Very short titles:       {removed_short_titles:,}",
    f"Duplicate URLs:          {removed_duplicate_urls:,}",
    f"Duplicate titles:        {removed_duplicate_titles:,}",
    "",
    "DATE RANGE AFTER CLEANING",
    "-" * 70,
]

if len(df):
    times = pd.to_datetime(df["published_new_york"], errors="coerce", utc=True).dt.tz_convert("America/New_York")
    lines += [f"Earliest:                {times.min()}", f"Latest:                  {times.max()}", ""]
else:
    lines += ["No rows remain after cleaning.", ""]

if "source" in df.columns:
    lines += ["ARTICLES BY SOURCE", "-" * 70]
    for source, count in df["source"].fillna("Unknown").value_counts().items():
        lines.append(f"{source}: {count:,}")
    lines.append("")

if "ticker_query" in df.columns:
    lines += ["ARTICLES BY TICKER", "-" * 70]
    for ticker, count in df["ticker_query"].fillna("Unknown").replace("", "Unknown").value_counts().items():
        lines.append(f"{ticker}: {count:,}")
    lines.append("")

lines += ["OUTPUT", "-" * 70, f"Clean dataset: {OUTPUT_FILE}", ""]
REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
