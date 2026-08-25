# ============================================================
# PHASE 2 - STEP 1
# REQUESTS + BEAUTIFULSOUP ARTICLE SCRAPER
#
# Google Colab version
#
# This program:
#   1. Reads Phase 1 URLs
#   2. Scrapes using requests
#   3. Extracts title / author / date / article text
#   4. Runs requests scraping in parallel
#   5. Saves successful articles immediately
#   6. Sends failed/blocked pages to browser_queue.csv
#   7. Saves progress continuously
#   8. Can safely resume after interruption
#
# NO PLAYWRIGHT
# NO ASYNCIO
# ============================================================


import csv
import os
import re
import json
import time
import random
import threading

import requests

from bs4 import BeautifulSoup

from concurrent.futures import ThreadPoolExecutor, as_completed


# ============================================================
# 1. CONFIGURATION
# ============================================================

# ------------------------------------------------------------
# INPUT
# ------------------------------------------------------------

INPUT_FILE = (
    "/content/drive/MyDrive/"
    "scraping_project/phase1_actual_urls.csv"
)


# ------------------------------------------------------------
# OUTPUT DIRECTORY
# ------------------------------------------------------------

OUTPUT_DIR = (
    "/content/drive/MyDrive/"
    "scraping_project/phase2_step1"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ------------------------------------------------------------
# OUTPUT FILES
# ------------------------------------------------------------

SUCCESS_FILE = os.path.join(
    OUTPUT_DIR,
    "step1_successful_articles.csv"
)


BROWSER_QUEUE_FILE = os.path.join(
    OUTPUT_DIR,
    "step1_browser_queue.csv"
)


PROGRESS_FILE = os.path.join(
    OUTPUT_DIR,
    "step1_progress.json"
)


ERROR_FILE = os.path.join(
    OUTPUT_DIR,
    "step1_errors.csv"
)


# ------------------------------------------------------------
# NUMBER OF WORKERS
# ------------------------------------------------------------

# This is deliberately moderate.
#
# More workers does NOT always mean faster.
# Too many simultaneous requests can cause:
#   - connection errors
#   - 429 responses
#   - Colab/network instability
#
# Start with 16.
# ------------------------------------------------------------

WORKERS = 16


# ------------------------------------------------------------
# REQUEST SETTINGS
# ------------------------------------------------------------

REQUEST_TIMEOUT = 20

RETRIES = 2


# ------------------------------------------------------------
# SMALL POLITE DELAY
# ------------------------------------------------------------

MIN_DELAY = 0.10

MAX_DELAY = 0.40


# ------------------------------------------------------------
# MINIMUM ARTICLE TEXT
# ------------------------------------------------------------

MIN_ARTICLE_LENGTH = 300


# ============================================================
# 2. OUTPUT COLUMNS
# ============================================================

SUCCESS_FIELDS = [

    "source",

    "url",

    "title",

    "author",

    "published_date",

    "article_text",

    "scrape_method",

    "status",

]


QUEUE_FIELDS = [

    "source",

    "url",

    "reason",

]


ERROR_FIELDS = [

    "source",

    "url",

    "error",

]


# ============================================================
# 3. USER AGENT
# ============================================================

HEADERS = {

    "User-Agent": (
        "Mozilla/5.0 "
        "(Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 "
        "(KHTML, like Gecko) "
        "Chrome/151.0.0.0 "
        "Safari/537.36"
    ),

    "Accept": (
        "text/html,"
        "application/xhtml+xml,"
        "application/xml;q=0.9,"
        "*/*;q=0.8"
    ),

    "Accept-Language": (
        "en-US,en;q=0.9"
    ),

    "Accept-Encoding": (
        "gzip, deflate"
    ),

    "Connection": "keep-alive",

}


# ============================================================
# 4. THREAD LOCAL SESSION
# ============================================================
#
# Each worker gets its own requests.Session.
#
# This is safer than sharing ONE Session between threads.
# ============================================================

thread_local = threading.local()


def get_session():

    if not hasattr(
        thread_local,
        "session"
    ):

        session = requests.Session()

        session.headers.update(
            HEADERS
        )

        thread_local.session = session

    return thread_local.session


# ============================================================
# 5. TEXT CLEANING
# ============================================================

def clean_text(value):

    if value is None:

        return ""

    value = str(value)

    value = re.sub(
        r"\s+",
        " ",
        value
    )

    return value.strip()


# ============================================================
# 6. CLEAN URL
# ============================================================

def clean_url(url):

    if not url:

        return ""

    url = str(url).strip()

    # Handles Markdown links if they accidentally exist.
    #
    # Example:
    # [https://example.com](https://example.com)
    #

    markdown_match = re.match(
        r"^\[.*?\]\((https?://.*?)\)$",
        url
    )

    if markdown_match:

        url = markdown_match.group(1)

    # Remove surrounding brackets
    url = url.strip("[]() ")

    return url


# ============================================================
# 7. META TAG HELPER
# ============================================================

def get_meta(
    soup,
    attr,
    value
):

    tag = soup.find(
        "meta",
        attrs={
            attr: value
        }
    )

    if not tag:

        return ""

    return clean_text(
        tag.get(
            "content",
            ""
        )
    )


# ============================================================
# 8. JSON-LD EXTRACTION
# ============================================================

def get_jsonld_objects(
    soup
):

    objects = []

    scripts = soup.find_all(
        "script",
        attrs={
            "type": "application/ld+json"
        }
    )

    for script in scripts:

        raw = (
            script.string
            or
            script.get_text()
        )

        if not raw:

            continue

        raw = raw.strip()

        try:

            data = json.loads(
                raw
            )

        except Exception:

            # Some websites have
            # slightly malformed JSON-LD.
            continue

        if isinstance(
            data,
            list
        ):

            objects.extend(
                data
            )

        elif isinstance(
            data,
            dict
        ):

            objects.append(
                data
            )

    return objects


# ============================================================
# 9. FIND ARTICLE JSON-LD
# ============================================================

def find_article_jsonld(
    objects
):

    article_types = {

        "Article",

        "NewsArticle",

        "Report",

        "ReportageNewsArticle",

        "AnalysisNewsArticle",

        "OpinionNewsArticle",

        "LiveBlogPosting",

    }


    for obj in objects:

        if not isinstance(
            obj,
            dict
        ):

            continue


        candidates = [

            obj

        ]


        graph = obj.get(
            "@graph"
        )


        if isinstance(
            graph,
            list
        ):

            candidates.extend(
                graph
            )


        for item in candidates:

            if not isinstance(
                item,
                dict
            ):

                continue


            article_type = item.get(
                "@type"
            )


            if isinstance(
                article_type,
                list
            ):

                types = set(
                    article_type
                )

            else:

                types = {
                    article_type
                }


            if types.intersection(
                article_types
            ):

                return item


    return None


# ============================================================
# 10. TITLE
# ============================================================

def extract_title(
    soup,
    article
):

    # --------------------------------------------------------
    # JSON-LD
    # --------------------------------------------------------

    if article:

        value = clean_text(
            article.get(
                "headline"
            )
        )

        if value:

            return value


    # --------------------------------------------------------
    # META
    # --------------------------------------------------------

    for attr, value in [

        (
            "property",
            "og:title"
        ),

        (
            "name",
            "twitter:title"
        ),

        (
            "name",
            "title"
        ),

    ]:

        result = get_meta(
            soup,
            attr,
            value
        )

        if result:

            return result


    # --------------------------------------------------------
    # HTML
    # --------------------------------------------------------

    selectors = [

        "h1",

        "[itemprop='headline']",

        "[class*='headline']",

        "[class*='Headline']",

        "[class*='article-title']",

        "[class*='articleTitle']",

        "[class*='post-title']",

        "[class*='postTitle']",

        "[class*='entry-title']",

        "[class*='entryTitle']",

        "[id*='headline']",

        "[id*='article-title']",

    ]


    for selector in selectors:

        try:

            elements = soup.select(
                selector
            )

        except Exception:

            continue


        for tag in elements:

            value = clean_text(

                tag.get_text(
                    " ",
                    strip=True
                )

            )

            if 5 <= len(value) <= 500:

                return value


    # --------------------------------------------------------
    # HTML TITLE
    # --------------------------------------------------------

    if soup.title:

        return clean_text(

            soup.title.get_text(
                " ",
                strip=True
            )

        )


    return ""


# ============================================================
# 11. AUTHOR
# ============================================================

def extract_author(
    soup,
    article
):

    # --------------------------------------------------------
    # JSON-LD
    # --------------------------------------------------------

    if article:

        author = article.get(
            "author"
        )


        if isinstance(
            author,
            dict
        ):

            value = clean_text(
                author.get(
                    "name"
                )
            )

            if value:

                return value


        if isinstance(
            author,
            list
        ):

            names = []


            for item in author:

                if isinstance(
                    item,
                    dict
                ):

                    name = item.get(
                        "name",
                        ""
                    )

                else:

                    name = item


                name = clean_text(
                    name
                )


                if name:

                    names.append(
                        name
                    )


            if names:

                return ", ".join(
                    dict.fromkeys(
                        names
                    )
                )


        if isinstance(
            author,
            str
        ):

            value = clean_text(
                author
            )

            if value:

                return value


    # --------------------------------------------------------
    # META
    # --------------------------------------------------------

    for attr, value in [

        (
            "name",
            "author"
        ),

        (
            "property",
            "article:author"
        ),

        (
            "name",
            "parsely-author"
        ),

        (
            "name",
            "sailthru.author"
        ),

    ]:

        result = get_meta(
            soup,
            attr,
            value
        )

        if result:

            return result


    # --------------------------------------------------------
    # HTML
    # --------------------------------------------------------

    selectors = [

        "[rel='author']",

        "[itemprop='author']",

        ".author",

        ".byline",

        ".by-line",

        ".article-author",

        ".author-name",

        ".post-author",

        ".entry-author",

        "[class*='author']",

        "[class*='Author']",

        "[class*='byline']",

        "[class*='Byline']",

    ]


    for selector in selectors:

        try:

            elements = soup.select(
                selector
            )

        except Exception:

            continue


        for tag in elements:

            value = clean_text(

                tag.get_text(
                    " ",
                    strip=True
                )

            )


            value = re.sub(

                r"^(by|written by|author)"
                r"\s*:?\s*",

                "",

                value,

                flags=re.IGNORECASE

            )


            if (
                value
                and
                len(value) <= 200
            ):

                return value


    return ""


# ============================================================
# 12. DATE
# ============================================================

def extract_date(
    soup,
    article
):

    # --------------------------------------------------------
    # JSON-LD
    # --------------------------------------------------------

    if article:

        for field in [

            "datePublished",

            "dateCreated",

            "dateModified",

        ]:

            value = clean_text(

                article.get(
                    field
                )

            )

            if value:

                return value


    # --------------------------------------------------------
    # META
    # --------------------------------------------------------

    for attr, value in [

        (
            "property",
            "article:published_time"
        ),

        (
            "property",
            "article:modified_time"
        ),

        (
            "name",
            "date"
        ),

        (
            "name",
            "publishdate"
        ),

        (
            "name",
            "pubdate"
        ),

        (
            "name",
            "parsely-pub-date"
        ),

        (
            "name",
            "dc.date"
        ),

        (
            "name",
            "dcterms.date"
        ),

    ]:

        result = get_meta(
            soup,
            attr,
            value
        )

        if result:

            return result


    # --------------------------------------------------------
    # TIME TAG
    # --------------------------------------------------------

    for tag in soup.find_all(
        "time"
    ):

        value = clean_text(
            tag.get(
                "datetime"
            )
        )

        if value:

            return value


        value = clean_text(

            tag.get_text(
                " ",
                strip=True
            )

        )

        if value:

            return value


    # --------------------------------------------------------
    # HTML SELECTORS
    # --------------------------------------------------------

    selectors = [

        ".published",

        ".publish-date",

        ".published-date",

        ".publication-date",

        ".article-date",

        ".post-date",

        ".entry-date",

        "[class*='publish']",

        "[class*='Publish']",

        "[class*='date']",

        "[class*='Date']",

    ]


    for selector in selectors:

        try:

            elements = soup.select(
                selector
            )

        except Exception:

            continue


        for tag in elements:

            value = clean_text(

                tag.get_text(
                    " ",
                    strip=True
                )

            )


            if (
                value
                and
                len(value) < 150
            ):

                return value


    return ""


# ============================================================
# 13. ARTICLE TEXT
# ============================================================

def extract_article_text(
    soup,
    article
):

    # --------------------------------------------------------
    # JSON-LD
    # --------------------------------------------------------

    if article:

        body = clean_text(

            article.get(
                "articleBody"
            )

        )

        if len(body) >= MIN_ARTICLE_LENGTH:

            return body


    # --------------------------------------------------------
    # CREATE CLEAN COPY
    # --------------------------------------------------------

    working = BeautifulSoup(
        str(soup),
        "html.parser"
    )


    # --------------------------------------------------------
    # REMOVE NON-CONTENT
    # --------------------------------------------------------

    for tag_name in [

        "script",

        "style",

        "noscript",

        "svg",

        "nav",

        "footer",

        "form",

        "iframe",

        "aside",

        "button",

    ]:

        for tag in working.find_all(
            tag_name
        ):

            tag.decompose()


    # --------------------------------------------------------
    # ARTICLE CONTAINERS
    # --------------------------------------------------------

    selectors = [

        "[itemprop='articleBody']",

        "article",

        "[class*='article-body']",

        "[class*='articleBody']",

        "[class*='article-content']",

        "[class*='articleContent']",

        "[class*='story-body']",

        "[class*='storyBody']",

        "[class*='story-content']",

        "[class*='storyContent']",

        "[class*='post-content']",

        "[class*='postContent']",

        "[class*='entry-content']",

        "[class*='entryContent']",

        "main",

    ]


    candidates = []


    for selector in selectors:

        try:

            containers = working.select(
                selector
            )

        except Exception:

            continue


        for container in containers:

            paragraphs = container.find_all(
                "p"
            )


            pieces = []


            for paragraph in paragraphs:

                text = clean_text(

                    paragraph.get_text(
                        " ",
                        strip=True
                    )

                )


                if len(text) >= 25:

                    pieces.append(
                        text
                    )


            candidate = "\n".join(
                pieces
            )


            if len(candidate) >= MIN_ARTICLE_LENGTH:

                candidates.append(
                    candidate
                )


    # --------------------------------------------------------
    # BEST CONTAINER
    # --------------------------------------------------------

    if candidates:

        return max(
            candidates,
            key=len
        )


    # --------------------------------------------------------
    # FINAL FALLBACK
    # --------------------------------------------------------

    pieces = []


    for paragraph in working.find_all(
        "p"
    ):

        text = clean_text(

            paragraph.get_text(
                " ",
                strip=True
            )

        )


        if len(text) >= 30:

            pieces.append(
                text
            )


    candidate = "\n".join(
        pieces
    )


    if len(candidate) >= MIN_ARTICLE_LENGTH:

        return candidate


    return ""


# ============================================================
# 14. COMPLETE EXTRACTION
# ============================================================

def extract_article(
    html
):

    soup = BeautifulSoup(
        html,
        "html.parser"
    )


    jsonld_objects = (
        get_jsonld_objects(
            soup
        )
    )


    article = (
        find_article_jsonld(
            jsonld_objects
        )
    )


    data = {

        "title": extract_title(
            soup,
            article
        ),

        "author": extract_author(
            soup,
            article
        ),

        "published_date": extract_date(
            soup,
            article
        ),

        "article_text": extract_article_text(
            soup,
            article
        ),

    }


    return data


# ============================================================
# 15. QUALITY CHECK
# ============================================================

def extraction_is_good(
    data
):

    title_ok = (

        len(
            data.get(
                "title",
                ""
            )
        ) >= 5

    )


    article_ok = (

        len(
            data.get(
                "article_text",
                ""
            )
        ) >= MIN_ARTICLE_LENGTH

    )


    return (
        title_ok
        and
        article_ok
    )


# ============================================================
# 16. PAGE TYPE DETECTION
# ============================================================

def classify_response(
    response
):

    status = response.status_code

    html = response.text.lower()


    # --------------------------------------------------------
    # CAPTCHA
    # --------------------------------------------------------

    captcha_terms = [

        "captcha",

        "verify you are human",

        "verify you're human",

        "human verification",

        "are you a robot",

        "robot check",

    ]


    for term in captcha_terms:

        if term in html:

            return "captcha"


    # --------------------------------------------------------
    # PAYWALL / LOGIN
    # --------------------------------------------------------

    paywall_terms = [

        "subscribe to continue",

        "subscription required",

        "subscribe to read",

        "subscriber-only",

        "subscribers only",

        "premium content",

        "sign in to continue reading",

    ]


    for term in paywall_terms:

        if term in html:

            return "paywall"


    # --------------------------------------------------------
    # HTTP BLOCK
    # --------------------------------------------------------

    if status in [

        401,

        403,

        429,

        451,

        503,

    ]:

        return "blocked"


    return "normal"


# ============================================================
# 17. SCRAPE ONE URL
# ============================================================

def scrape_one(
    row
):

    source = row["source"]

    url = row["url"]


    # Small randomized delay.
    #
    # This is simply to avoid making every request
    # at exactly the same instant.
    #

    time.sleep(
        random.uniform(
            MIN_DELAY,
            MAX_DELAY
        )
    )


    session = get_session()


    last_error = ""


    for attempt in range(
        RETRIES + 1
    ):

        try:

            response = session.get(

                url,

                timeout=REQUEST_TIMEOUT,

                allow_redirects=True

            )


            classification = (
                classify_response(
                    response
                )
            )


            # ------------------------------------------------
            # CAPTCHA / PAYWALL / BLOCK
            # ------------------------------------------------

            if classification != "normal":

                return {

                    "type": "queue",

                    "source": source,

                    "url": url,

                    "reason": classification,

                }


            # ------------------------------------------------
            # EXTRACT
            # ------------------------------------------------

            data = extract_article(

                response.text

            )


            # ------------------------------------------------
            # SUCCESS
            # ------------------------------------------------

            if extraction_is_good(
                data
            ):

                return {

                    "type": "success",

                    "source": source,

                    "url": url,

                    "data": data,

                }


            # ------------------------------------------------
            # HTML LOADED BUT ARTICLE
            # WAS NOT FOUND
            # ------------------------------------------------

            last_error = (
                "Article content "
                "could not be extracted"
            )


        except requests.exceptions.Timeout:

            last_error = "Request timeout"


        except requests.exceptions.ConnectionError:

            last_error = "Connection error"


        except requests.exceptions.RequestException as error:

            last_error = str(
                error
            )


        except Exception as error:

            last_error = str(
                error
            )


        # ----------------------------------------------------
        # RETRY DELAY
        # ----------------------------------------------------

        if attempt < RETRIES:

            time.sleep(

                random.uniform(
                    0.5,
                    1.5
                )

            )


    # --------------------------------------------------------
    # ALL RETRIES FAILED
    # --------------------------------------------------------

    return {

        "type": "queue",

        "source": source,

        "url": url,

        "reason": last_error,

    }


# ============================================================
# 18. CSV INITIALIZATION
# ============================================================

def initialize_file(
    filename,
    fields
):

    if os.path.exists(
        filename
    ):

        return


    with open(

        filename,

        "w",

        encoding="utf-8",

        newline=""

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=fields

        )

        writer.writeheader()


# ============================================================
# 19. LOAD COMPLETED URLS
# ============================================================

def load_completed_urls():

    completed = set()


    # --------------------------------------------------------
    # SUCCESS FILE
    # --------------------------------------------------------

    if os.path.exists(
        SUCCESS_FILE
    ):

        with open(

            SUCCESS_FILE,

            "r",

            encoding="utf-8",

            newline=""

        ) as file:

            reader = csv.DictReader(
                file
            )


            for row in reader:

                url = clean_url(
                    row.get(
                        "url",
                        ""
                    )
                )


                if url:

                    completed.add(
                        url
                    )


    # --------------------------------------------------------
    # BROWSER QUEUE
    # --------------------------------------------------------

    if os.path.exists(
        BROWSER_QUEUE_FILE
    ):

        with open(

            BROWSER_QUEUE_FILE,

            "r",

            encoding="utf-8",

            newline=""

        ) as file:

            reader = csv.DictReader(
                file
            )


            for row in reader:

                url = clean_url(
                    row.get(
                        "url",
                        ""
                    )
                )


                if url:

                    completed.add(
                        url
                    )


    return completed


# ============================================================
# 20. APPEND SUCCESS
# ============================================================

def append_success(
    result
):

    data = result["data"]


    row = {

        "source":
            result["source"],

        "url":
            result["url"],

        "title":
            data.get(
                "title",
                ""
            ),

        "author":
            data.get(
                "author",
                ""
            ),

        "published_date":
            data.get(
                "published_date",
                ""
            ),

        "article_text":
            data.get(
                "article_text",
                ""
            ),

        "scrape_method":
            "requests+BeautifulSoup",

        "status":
            "success",

    }


    with open(

        SUCCESS_FILE,

        "a",

        encoding="utf-8",

        newline=""

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=SUCCESS_FIELDS

        )

        writer.writerow(
            row
        )


# ============================================================
# 21. APPEND BROWSER QUEUE
# ============================================================

def append_browser_queue(
    result
):

    row = {

        "source":
            result["source"],

        "url":
            result["url"],

        "reason":
            result["reason"],

    }


    with open(

        BROWSER_QUEUE_FILE,

        "a",

        encoding="utf-8",

        newline=""

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=QUEUE_FIELDS

        )

        writer.writerow(
            row
        )


# ============================================================
# 22. APPEND ERROR
# ============================================================

def append_error(
    result
):

    row = {

        "source":
            result["source"],

        "url":
            result["url"],

        "error":
            result["reason"],

    }


    with open(

        ERROR_FILE,

        "a",

        encoding="utf-8",

        newline=""

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=ERROR_FIELDS

        )

        writer.writerow(
            row
        )


# ============================================================
# 23. LOAD INPUT CSV
# ============================================================

def load_input():

    if not os.path.exists(
        INPUT_FILE
    ):

        raise FileNotFoundError(

            "\nInput file was not found:\n"
            + INPUT_FILE
            + "\n\n"
            "Check INPUT_FILE at the top "
            "of the program."

        )


    rows = []


    with open(

        INPUT_FILE,

        "r",

        encoding="utf-8-sig",

        newline=""

    ) as file:

        reader = csv.DictReader(
            file
        )


        if not reader.fieldnames:

            raise ValueError(
                "CSV has no header."
            )


        # ----------------------------------------------------
        # Check columns
        # ----------------------------------------------------

        if (
            "source"
            not in reader.fieldnames
        ):

            raise ValueError(

                "CSV must contain "
                "a 'source' column."

            )


        if (
            "url"
            not in reader.fieldnames
        ):

            raise ValueError(

                "CSV must contain "
                "a 'url' column."

            )


        seen = set()


        for row in reader:

            source = clean_text(
                row.get(
                    "source",
                    ""
                )
            )


            url = clean_url(
                row.get(
                    "url",
                    ""
                )
            )


            if not source:

                continue


            if not url:

                continue


            if not url.startswith(
                (
                    "http://",
                    "https://"
                )
            ):

                continue


            # Remove duplicates
            key = url.lower()


            if key in seen:

                continue


            seen.add(
                key
            )


            rows.append({

                "source":
                    source,

                "url":
                    url,

            })


    return rows


# ============================================================
# 24. MAIN
# ============================================================

def main():

    start_time = time.time()


    print()
    print("=" * 80)
    print("PHASE 2 — STEP 1")
    print("REQUESTS + BEAUTIFULSOUP")
    print("=" * 80)


    # --------------------------------------------------------
    # Initialize output files
    # --------------------------------------------------------

    initialize_file(
        SUCCESS_FILE,
        SUCCESS_FIELDS
    )


    initialize_file(
        BROWSER_QUEUE_FILE,
        QUEUE_FIELDS
    )


    initialize_file(
        ERROR_FILE,
        ERROR_FIELDS
    )


    # --------------------------------------------------------
    # Load input
    # --------------------------------------------------------

    print()
    print("STEP 1: Loading Phase 1 URLs...")


    rows = load_input()


    print(
        f"Total unique URLs found: "
        f"{len(rows):,}"
    )


    # --------------------------------------------------------
    # Load completed URLs
    # --------------------------------------------------------

    completed = load_completed_urls()


    print(
        f"Already processed: "
        f"{len(completed):,}"
    )


    remaining = [

        row

        for row in rows

        if row["url"].lower()
        not in {
            x.lower()
            for x in completed
        }

    ]


    print(
        f"Remaining URLs: "
        f"{len(remaining):,}"
    )


    if not remaining:

        print()
        print(
            "Nothing left to process."
        )

        print(
            "Step 1 is already complete."
        )

        return


    # --------------------------------------------------------
    # START PARALLEL SCRAPING
    # --------------------------------------------------------

    print()
    print("=" * 80)

    print(
        "STEP 2: Starting parallel HTTP scraping..."
    )

    print("=" * 80)

    print(
        f"Workers: {WORKERS}"
    )

    print(
        f"Timeout: {REQUEST_TIMEOUT} seconds"
    )

    print(
        f"Retries per URL: {RETRIES}"
    )

    print()


    successful = 0

    browser_queue = 0

    errors = 0

    processed = 0


    # --------------------------------------------------------
    # THREAD POOL
    # --------------------------------------------------------

    with ThreadPoolExecutor(

        max_workers=WORKERS

    ) as executor:


        futures = {

            executor.submit(
                scrape_one,
                row
            ):
                row

            for row in remaining

        }


        for future in as_completed(
            futures
        ):

            row = futures[
                future
            ]


            processed += 1


            try:

                result = (
                    future.result()
                )


            except Exception as error:

                result = {

                    "type":
                        "error",

                    "source":
                        row["source"],

                    "url":
                        row["url"],

                    "reason":
                        str(error),

                }


            # ------------------------------------------------
            # SUCCESS
            # ------------------------------------------------

            if result["type"] == "success":

                append_success(
                    result
                )

                successful += 1


                print(

                    f"[{processed:,}/"
                    f"{len(remaining):,}] "
                    f"✅ SUCCESS | "
                    f"{row['source']} | "
                    f"{result['data']['title'][:70]}"

                )


            # ------------------------------------------------
            # BROWSER QUEUE
            # ------------------------------------------------

            elif result["type"] == "queue":

                append_browser_queue(
                    result
                )

                browser_queue += 1


                print(

                    f"[{processed:,}/"
                    f"{len(remaining):,}] "
                    f"➡️ BROWSER | "
                    f"{row['source']} | "
                    f"{result['reason']}"

                )


            # ------------------------------------------------
            # ERROR
            # ------------------------------------------------

            else:

                append_error(
                    result
                )

                errors += 1


                print(

                    f"[{processed:,}/"
                    f"{len(remaining):,}] "
                    f"❌ ERROR | "
                    f"{row['source']} | "
                    f"{result['reason']}"

                )


            # ------------------------------------------------
            # PROGRESS REPORT
            # ------------------------------------------------

            if (

                processed % 100 == 0

                or

                processed == len(remaining)

            ):

                percent = (

                    processed
                    /
                    len(remaining)
                    *
                    100

                )


                print()
                print(
                    "-" * 80
                )

                print(
                    "PROGRESS"
                )

                print(

                    f"Done: "
                    f"{processed:,}/"
                    f"{len(remaining):,} "
                    f"({percent:.1f}%)"

                )

                print(
                    f"Successful: "
                    f"{successful:,}"
                )

                print(
                    f"Going to browser: "
                    f"{browser_queue:,}"
                )

                print(
                    f"Errors: "
                    f"{errors:,}"
                )

                print(
                    "-" * 80
                )



    # ========================================================
    # FINAL REPORT
    # ========================================================

    elapsed = (
        time.time()
        -
        start_time
    )


    print()
    print()
    print("#" * 80)

    print(
        "PHASE 2 — STEP 1 COMPLETE"
    )

    print("#" * 80)

    print()

    print(
        f"Input URLs: "
        f"{len(rows):,}"
    )

    print(
        f"Already completed before run: "
        f"{len(completed):,}"
    )

    print(
        f"Processed this run: "
        f"{processed:,}"
    )

    print()

    print(
        f"Successful: "
        f"{successful:,}"
    )

    print(
        f"Going to browser: "
        f"{browser_queue:,}"
    )

    print(
        f"Errors: "
        f"{errors:,}"
    )

    print()

    print(
        "Files saved in:"
    )

    print(
        OUTPUT_DIR
    )

    print()

    print(
        "Successful articles:"
    )

    print(
        SUCCESS_FILE
    )

    print()

    print(
        "Browser queue:"
    )

    print(
        BROWSER_QUEUE_FILE
    )

    print()

    print(
        "Runtime:"
        f" {elapsed / 60:.1f} minutes"
    )

    print()

    print(
        "You can safely run this program again."
    )

    print(
        "Already processed URLs will be skipped."
    )

    print()

    print("#" * 80)


# ============================================================
# START
# ============================================================

main()