import feedparser

from scraper.common import fetch, timestamp_fields

FEEDS = [
    "https://www.globenewswire.com/RssFeed/subjectcode/13-Mergers%20and%20Acquisitions/feedTitle/GlobeNewswire%20-%20Mergers%20and%20Acquisitions",
    "https://www.globenewswire.com/RssFeed/subjectcode/14-Earnings%20Releases/feedTitle/GlobeNewswire%20-%20Earnings%20Releases",
]


def collect_company(company, ticker, timeout, retries):
    rows = []
    failures = []

    for url in FEEDS:
        try:
            response = fetch(url, timeout, retries)
            feed = feedparser.parse(response.content)

            for entry in feed.entries:
                title = entry.get("title", "").strip()
                summary = entry.get("summary", "").strip()
                text = f"{title} {summary}".lower()

                if company.lower() not in text and ticker.lower() not in text:
                    continue

                raw_time = (
                    entry.get("published")
                    or entry.get("updated")
                    or entry.get("pubDate")
                )
                utc_time, ny_time, pub_date = timestamp_fields(raw_time)

                if not utc_time:
                    continue

                rows.append({
                    "title": title,
                    "url": entry.get("link", "").strip(),
                    "published_raw": raw_time,
                    "published_utc": utc_time,
                    "published_new_york": ny_time,
                    "published_date": pub_date,
                    "source": "GlobeNewswire RSS",
                    "company_query": company,
                    "ticker_query": ticker,
                    "query": "RSS company/ticker filter",
                })

        except Exception as exc:
            failures.append({
                "source": "GlobeNewswire RSS",
                "company": company,
                "ticker": ticker,
                "query": "",
                "url": url,
                "error": str(exc),
            })

    return rows, failures
