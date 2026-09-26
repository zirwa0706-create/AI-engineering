import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

import config
from scraper.common import polite_delay
from scraper.google_news import collect_company as google_collect
from scraper.prnewswire import collect_company as pr_collect
from scraper.globenewswire import collect_company as globe_collect
from scraper.yahoo import collect_company as yahoo_collect


print("=" * 70)
print("STOCK NEWS COLLECTION")
print("=" * 70)
print(f"Date range: {config.START_DATE} -> {config.END_DATE}")
print(f"Companies:  {len(config.COMPANIES)}")
print(f"Workers:    {config.MAX_WORKERS}")
print()

config.DATA_DIR.mkdir(parents=True, exist_ok=True)

lock = threading.Lock()
all_rows = []
all_failures = []


def process_company(item):
    company, ticker = item
    company_rows = []
    company_failures = []

    polite_delay(config.MIN_DELAY, config.MAX_DELAY)

    rows, failures = google_collect(
        company,
        ticker,
        config.GOOGLE_QUERIES_PER_COMPANY,
        config.MAX_ITEMS_PER_QUERY,
        config.REQUEST_TIMEOUT,
        config.MAX_RETRIES,
    )
    company_rows.extend(rows)
    company_failures.extend(failures)

    rows, failures = pr_collect(
        company, ticker, config.REQUEST_TIMEOUT, config.MAX_RETRIES
    )
    company_rows.extend(rows)
    company_failures.extend(failures)

    rows, failures = globe_collect(
        company, ticker, config.REQUEST_TIMEOUT, config.MAX_RETRIES
    )
    company_rows.extend(rows)
    company_failures.extend(failures)

    rows, failures = yahoo_collect(
        company, ticker, config.REQUEST_TIMEOUT, config.MAX_RETRIES, 25
    )
    company_rows.extend(rows)
    company_failures.extend(failures)

    return company, ticker, company_rows, company_failures


def save_progress():
    with lock:
        raw_df = pd.DataFrame(all_rows)

        if not raw_df.empty:
            raw_df.to_csv(
                config.RAW_FILE,
                index=False,
                encoding="utf-8-sig",
            )

            clean_df = (
                raw_df
                .drop_duplicates(subset=["url"])
                .sort_values("published_utc")
                .reset_index(drop=True)
            )

            clean_df.to_csv(
                config.CLEAN_FILE,
                index=False,
                encoding="utf-8-sig",
            )

        if all_failures:
            pd.DataFrame(all_failures).to_csv(
                config.FAILED_FILE,
                index=False,
                encoding="utf-8-sig",
            )

        raw_count = len(all_rows)
        unique_count = (
            raw_df["url"].nunique()
            if not raw_df.empty and "url" in raw_df
            else 0
        )

        config.PROGRESS_FILE.write_text(
            json.dumps(
                {
                    "articles_raw": raw_count,
                    "articles_unique": unique_count,
                    "failures": len(all_failures),
                },
                indent=2,
            ),
            encoding="utf-8",
        )


items = list(config.COMPANIES.items())
completed = 0

with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as executor:
    futures = {
        executor.submit(process_company, item): item
        for item in items
    }

    for future in as_completed(futures):
        company, ticker = futures[future]

        try:
            company_name, ticker_name, rows, failures = future.result()
            all_rows.extend(rows)
            all_failures.extend(failures)
            completed += 1

            unique_urls = len({
                row.get("url")
                for row in all_rows
                if row.get("url")
            })

            print(
                f"[{completed:>3}/{len(items)}] "
                f"{company_name:<18} "
                f"{ticker_name:<6} "
                f"new={len(rows):>4} "
                f"total={len(all_rows):>5} "
                f"unique={unique_urls:>5} "
                f"failures={len(failures):>2}"
            )

            save_progress()

        except Exception as exc:
            completed += 1
            all_failures.append({
                "source": "runner",
                "company": company,
                "ticker": ticker,
                "query": "",
                "url": "",
                "error": str(exc),
            })

            print(
                f"[{completed:>3}/{len(items)}] "
                f"{company:<18} ERROR: {exc}"
            )

save_progress()

print()
print("=" * 70)
print("COLLECTION COMPLETE")
print("=" * 70)

try:
    final_df = pd.read_csv(config.CLEAN_FILE)
    print(f"Raw articles:    {len(all_rows)}")
    print(f"Unique articles: {len(final_df)}")

    if "source" in final_df:
        print("\nArticles by source:")
        print(final_df["source"].value_counts().to_string())

    if "published_utc" in final_df and len(final_df):
        print(f"\nEarliest timestamp: {final_df['published_utc'].min()}")
        print(f"Latest timestamp:   {final_df['published_utc'].max()}")
except FileNotFoundError:
    print("No articles were collected.")

print()
print(f"Clean dataset: {config.CLEAN_FILE}")
print(f"Raw dataset:   {config.RAW_FILE}")
print(f"Failures:      {config.FAILED_FILE}")
