import random
import time
from datetime import timezone
from zoneinfo import ZoneInfo

import requests
from dateutil import parser as date_parser

NY_ZONE = ZoneInfo("America/New_York")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/153.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml, "
              "text/html;q=0.9, */*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def polite_delay(min_delay, max_delay):
    time.sleep(random.uniform(min_delay, max_delay))


def fetch(url, timeout, max_retries):
    last_error = None

    for attempt in range(max_retries):
        try:
            response = requests.get(
                url,
                headers=HEADERS,
                timeout=timeout,
            )
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_error = exc
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)

    raise last_error


def parse_datetime(value):
    if not value:
        return None

    try:
        dt = date_parser.parse(str(value))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, TypeError, OverflowError):
        return None


def timestamp_fields(value):
    dt_utc = parse_datetime(value)

    if dt_utc is None:
        return None, None, None

    dt_ny = dt_utc.astimezone(NY_ZONE)

    return (
        dt_utc.isoformat(),
        dt_ny.isoformat(),
        dt_ny.strftime("%Y-%m-%d"),
    )
