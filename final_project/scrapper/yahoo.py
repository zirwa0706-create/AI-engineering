import json
from urllib.parse import quote

from bs4 import BeautifulSoup

from scraper.common import fetch, timestamp_fields


def extract_datetime(soup):
    candidates = []

    for tag in soup.find_all("meta"):
        key = (
            tag.get("property")
            or tag.get("name")
            or tag.get("itemprop")
            or ""
        ).lower()

        if key in {
            "article:published_time",
            "datepublished",
            "pubdate",
            "date",
        }:
            value = tag.get("content")
            if value:
                candidates.append(value)

    for tag in soup.find_all("time"):
        value = tag.get("datetime")
        if value:
            candidates.append(value)

    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or script.get_text())
            objects = data if isinstance(data, list) else [data]

            for obj in objects:
                if isinstance(obj, dict) and obj.get("datePublished"):
                    candidates.append(obj["datePublished"])
        except (json.JSONDecodeError, TypeError):
            pass

    for candidate in candidates:
        fields = timestamp_fields(candidate)
        if fields[0]:
            return candidate, fields

    return None, (None, None, None)


def collect_company(company, ticker, timeout, retries, max_articles=25):
    query = quote(f"{company} stock")
    search_url = f"https://finance.yahoo.com/search?p={query}"

    rows = []
    failures = []

    try:
        response = fetch(search_url, timeout, retries)
        soup = BeautifulSoup(response.text, "html.parser")

        links = []
        seen = set()

        for a in soup.find_all("a", href=True):
            href = a["href"]

            if "/news/" not in href:
                continue

            if href.startswith("/"):
                href = "https://finance.yahoo.com" + href

            if href in seen:
                continue

            seen.add(href)

            title = a.get_text(" ", strip=True)

            if title:
                links.append((title, href))

            if len(links) >= max_articles:
                break

        for title, article_url in links:
            try:
                article_response = fetch(article_url, timeout, retries)
                article_soup = BeautifulSoup(
                    article_response.text,
                    "html.parser",
                )

                raw_time, fields = extract_datetime(article_soup)
                utc_time, ny_time, pub_date = fields

                if not utc_time:
                    continue

                rows.append({
                    "title": title,
                    "url": article_url,
                    "published_raw": raw_time,
                    "published_utc": utc_time,
                    "published_new_york": ny_time,
                    "published_date": pub_date,
                    "source": "Yahoo Finance",
                    "company_query": company,
                    "ticker_query": ticker,
                    "query": f"{company} stock",
                })

            except Exception as exc:
                failures.append({
                    "source": "Yahoo Finance",
                    "company": company,
                    "ticker": ticker,
                    "query": f"{company} stock",
                    "url": article_url,
                    "error": str(exc),
                })

    except Exception as exc:
        failures.append({
            "source": "Yahoo Finance",
            "company": company,
            "ticker": ticker,
            "query": f"{company} stock",
            "url": search_url,
            "error": str(exc),
        })

    return rows, failures
