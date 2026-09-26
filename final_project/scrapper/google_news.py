from urllib.parse import quote

import feedparser

from config import START_DATE, END_DATE
from scraper.common import fetch, timestamp_fields


def build_url(query):
    full_query = f'{query} after:{START_DATE} before:{END_DATE}'
    return (
        "https://news.google.com/rss/search?"
        f"q={quote(full_query)}&hl=en-US&gl=US&ceid=US:en"
    )


def collect_company(company, ticker, queries, max_items, timeout, retries):
    rows = []
    failures = []

    for query_template in queries:
        query = query_template.format(company=company)
        url = build_url(query)

        try:
            response = fetch(url, timeout, retries)
            feed = feedparser.parse(response.content)

            for entry in feed.entries[:max_items]:
                raw_time = (
                    entry.get("published")
                    or entry.get("updated")
                    or entry.get("pubDate")
                )

                utc_time, ny_time, pub_date = timestamp_fields(raw_time)

                if not utc_time:
                    continue

                rows.append({
                    "title": entry.get("title", "").strip(),
                    "url": entry.get("link", "").strip(),
                    "published_raw": raw_time,
                    "published_utc": utc_time,
                    "published_new_york": ny_time,
                    "published_date": pub_date,
                    "source": "Google News RSS",
                    "company_query": company,
                    "ticker_query": ticker,
                    "query": query,
                })

        except Exception as exc:
            failures.append({
                "source": "Google News RSS",
                "company": company,
                "ticker": ticker,
                "query": query,
                "url": url,
                "error": str(exc),
            })

    return rows, failures
