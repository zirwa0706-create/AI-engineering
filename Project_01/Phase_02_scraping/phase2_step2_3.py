"""
=================================================================================
 STEP 2 + STEP 3 — BROWSER SCRAPING + MANUAL CAPTCHA SOLVING
=================================================================================
Input : the "browser queue" CSV your Step 1 (requests+BeautifulSoup) produced —
        articles it couldn't scrape (columns: source, url, reason).

STEP 2 (this file, part A): headless Playwright, run in parallel across many
        tabs at once. Loads pages like a real browser (JS executes, so content
        hidden from plain requests becomes visible), with random delay + scroll
        to look human. Whatever succeeds is saved. Whatever hits a captcha is
        queued for Step 3. Whatever fails for some other reason (dead link,
        timeout) is saved separately — no point opening a window for those.

STEP 3 (this file, part B): headed Playwright — an ACTUAL BROWSER WINDOW opens
        on your screen, one URL at a time. You solve the captcha by hand in
        that window, then press Enter in the terminal/cell, and the script
        grabs the now-unlocked page and moves to the next one.

MUST be run locally (or anywhere with a real display) — Step 3's visible
window will not work in headless environments like Colab.

Output columns match your Step 1 file exactly:
   source, url, title, author, published_date, article_text, scrape_method, status
so you can just pd.concat() everything together at the end.
=================================================================================
"""

'''import subprocess
import sys


def _ensure(pip_name, import_name=None):
    import_name = import_name or pip_name
    try:
        __import__(import_name)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name])


for _pip, _imp in [("beautifulsoup4", "bs4"), ("lxml", "lxml"), ("pandas", "pandas"),
                    ("tqdm", "tqdm"), ("playwright", "playwright"), ("nest_asyncio", "nest_asyncio")]:
    _ensure(_pip, _imp)

subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=False)

import os
import re
import json
import time
import random
import asyncio
from datetime import datetime

import pandas as pd
from bs4 import BeautifulSoup
from tqdm.auto import tqdm
from playwright.async_api import async_playwright
from playwright.sync_api import sync_playwright

import nest_asyncio
nest_asyncio.apply()   # harmless locally; needed if run inside Jupyter/Colab


# =================================================================================
# CONFIG — EDIT THIS SECTION ONLY
# =================================================================================

STEP1_QUEUE_CSV = "step1_browser_queue.csv"          # input: Step 1's leftover/failed URLs
INPUT_SEP = ","                                       # your pasted files look tab-separated;
                                                        # set to "," if yours are comma CSVs

STEP2_OUTPUT_CSV = "step2_scraped_articles.csv"        # succeeded via headless browser
STEP2_UNRESOLVED_CSV = "step2_unresolved_errors.csv"   # failed, NOT a captcha (dead link/timeout)
STEP3_OUTPUT_CSV = "step3_manual_scraped_articles.csv" # succeeded after you solved captcha
STEP3_LEFTOVER_CSV = "step3_still_unresolved.csv"      # skipped / quit-out during manual review

# ---- Step 2 (headless, parallel) -----------------------------------------------
BROWSER_CONCURRENCY = 8          # concurrent tabs — raise if your machine/network can take it
BROWSER_TIMEOUT_MS = 25000
BROWSER_DELAY_RANGE = (1.5, 3.5)   # seconds, after page load before reading (human-like pause)
BROWSER_SCROLL_STEPS = (2, 5)      # random number of scroll actions
SAVE_INTERVAL_SECONDS = 20

# ---- Step 3 (headed, one at a time) ---------------------------------------------
STEP3_HEADLESS = False   # must stay False — this is the visible window you solve captchas in

# ---- quality bar / detection ----------------------------------------------------
MIN_CONTENT_CHARS = 200
CAPTCHA_KEYWORDS = [
    "captcha", "verify you are human", "are you a robot", "unusual traffic",
    "checking your browser", "enable javascript and cookies", "access denied",
    "cf-browser-verification", "just a moment", "request blocked", "403 forbidden",
]

HEADERS_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")

# =================================================================================
# END CONFIG
# =================================================================================


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------------
# FIELD EXTRACTION (multiple fallback strategies per field)
# ---------------------------------------------------------------------------------

def _json_ld_objects(soup):
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            data = json.loads(tag.string or tag.text or "")
        except Exception:
            continue
        if isinstance(data, list):
            for d in data:
                yield d
        elif isinstance(data, dict):
            if "@graph" in data and isinstance(data["@graph"], list):
                for d in data["@graph"]:
                    yield d
            else:
                yield data


def extract_title(soup):
    for prop in ("og:title", "twitter:title"):
        tag = soup.find("meta", property=prop) or soup.find("meta", attrs={"name": prop})
        if tag and tag.get("content"):
            return tag["content"].strip()
    for obj in _json_ld_objects(soup):
        if isinstance(obj, dict) and obj.get("headline"):
            return str(obj["headline"]).strip()
    if soup.title and soup.title.string:
        return soup.title.string.strip()
    h1 = soup.find("h1")
    if h1:
        return h1.get_text(strip=True)
    return ""


AUTHOR_CLASS_HINTS = ["byline", "author", "writer", "by-line", "article-author"]


def extract_author(soup):
    for obj in _json_ld_objects(soup):
        if isinstance(obj, dict) and "author" in obj:
            a = obj["author"]
            if isinstance(a, dict) and a.get("name"):
                return str(a["name"]).strip()
            if isinstance(a, list) and a:
                names = [x.get("name") for x in a if isinstance(x, dict) and x.get("name")]
                if names:
                    return ", ".join(names)
            if isinstance(a, str):
                return a.strip()
    tag = soup.find("meta", attrs={"name": "author"}) or soup.find("meta", property="article:author")
    if tag and tag.get("content"):
        return tag["content"].strip()
    rel_author = soup.find(attrs={"rel": "author"})
    if rel_author:
        text = rel_author.get_text(strip=True)
        if text:
            return text
    for hint in AUTHOR_CLASS_HINTS:
        el = soup.find(class_=re.compile(hint, re.I))
        if el:
            text = el.get_text(strip=True)
            if text and len(text) < 100:
                return re.sub(r'^by\s+', '', text, flags=re.I).strip()
    return ""


def extract_published_date(soup):
    for prop in ("article:published_time", "og:published_time"):
        tag = soup.find("meta", property=prop)
        if tag and tag.get("content"):
            return tag["content"].strip()
    for name in ("publish-date", "publishdate", "date", "pubdate", "sailthru.date"):
        tag = soup.find("meta", attrs={"name": name})
        if tag and tag.get("content"):
            return tag["content"].strip()
    for obj in _json_ld_objects(soup):
        if isinstance(obj, dict) and obj.get("datePublished"):
            return str(obj["datePublished"]).strip()
    time_tag = soup.find("time")
    if time_tag and time_tag.get("datetime"):
        return time_tag["datetime"].strip()
    if time_tag:
        text = time_tag.get_text(strip=True)
        if text:
            return text
    return ""


CONTENT_CLASS_HINTS = [
    "articleBody", "article-body", "article__body", "article__content", "post-content",
    "entry-content", "story-body", "storyBody", "content__article-body", "story-content",
    "articleContent", "c-entry-content", "post__content",
]


def extract_content(soup):
    for obj in _json_ld_objects(soup):
        if isinstance(obj, dict) and obj.get("articleBody"):
            text = str(obj["articleBody"]).strip()
            if len(text) >= MIN_CONTENT_CHARS:
                return text

    article = soup.find("article")
    if article:
        text = " ".join(p.get_text(" ", strip=True) for p in article.find_all("p"))
        if len(text) >= MIN_CONTENT_CHARS:
            return text

    for hint in CONTENT_CLASS_HINTS:
        container = soup.find(class_=re.compile(hint, re.I))
        if container:
            text = " ".join(p.get_text(" ", strip=True) for p in container.find_all("p"))
            if len(text) >= MIN_CONTENT_CHARS:
                return text

    best_div, best_len = None, 0
    for div in soup.find_all("div"):
        ps = div.find_all("p", recursive=False)
        if len(ps) < 3:
            continue
        text = " ".join(p.get_text(" ", strip=True) for p in ps)
        if len(text) > best_len:
            best_div, best_len = text, len(text)
    if best_len >= MIN_CONTENT_CHARS:
        return best_div

    return " ".join(p.get_text(" ", strip=True) for p in soup.find_all("p"))


def looks_like_captcha(html_text):
    head = (html_text or "")[:5000].lower()
    return any(kw in head for kw in CAPTCHA_KEYWORDS)


def parse_fields(html_text, url, source, scrape_method):
    soup = BeautifulSoup(html_text, "lxml")
    return {
        "source": source,
        "url": url,
        "title": extract_title(soup),
        "author": extract_author(soup),
        "published_date": extract_published_date(soup),
        "article_text": extract_content(soup),
        "scrape_method": scrape_method,
        "status": "success",
    }


def url_short(u, n=75):
    return u if len(u) <= n else u[:n] + "..."


# ---------------------------------------------------------------------------------
# STEP 2 — headless browser, parallel
# ---------------------------------------------------------------------------------

step2_success = []
step2_unresolved = []
step2_captcha_queue = []


async def scrape_one_headless(context, row, sem):
    url, source = row["url"], row.get("source", "")
    async with sem:
        page = await context.new_page()
        try:
            await page.goto(url, timeout=BROWSER_TIMEOUT_MS, wait_until="domcontentloaded")
            await asyncio.sleep(random.uniform(*BROWSER_DELAY_RANGE))
            for _ in range(random.randint(*BROWSER_SCROLL_STEPS)):
                await page.mouse.wheel(0, random.randint(400, 900))
                await asyncio.sleep(random.uniform(0.4, 1.1))
            html = await page.content()
            await page.close()

            if looks_like_captcha(html):
                step2_captcha_queue.append(row)
                log(f"  [STEP2 CAPTCHA] {source:<28} {url_short(url)}")
                return

            fields = parse_fields(html, url, source, "browser_headless")
            if len(fields["article_text"]) < MIN_CONTENT_CHARS:
                step2_unresolved.append({**row, "reason": "thin_content_after_browser"})
                log(f"  [STEP2 THIN]    {source:<28} {url_short(url)}")
                return

            step2_success.append(fields)
            log(f"  [STEP2 OK]      {source:<28} {url_short(url)}")
        except Exception as e:
            try:
                await page.close()
            except Exception:
                pass
            step2_unresolved.append({**row, "reason": f"error:{type(e).__name__}"})
            log(f"  [STEP2 FAIL]    {source:<28} {url_short(url)}  ({type(e).__name__})")


def save_step2():
    if step2_success:
        pd.DataFrame(step2_success).to_csv(STEP2_OUTPUT_CSV, index=False)
    if step2_unresolved:
        pd.DataFrame(step2_unresolved).to_csv(STEP2_UNRESOLVED_CSV, index=False)
    log(f"  [AUTOSAVE] {len(step2_success)} scraped, {len(step2_unresolved)} unresolved, "
        f"{len(step2_captcha_queue)} queued for manual @ {datetime.now().strftime('%H:%M:%S')}")


async def autosave_task(stop_event):
    while not stop_event.is_set():
        await asyncio.sleep(SAVE_INTERVAL_SECONDS)
        save_step2()


async def run_step2_async(rows):
    log(f"\n===== STEP 2: headless browser pass over {len(rows)} articles "
        f"({BROWSER_CONCURRENCY} concurrent tabs) =====\n")
    sem = asyncio.Semaphore(BROWSER_CONCURRENCY)
    stop_event = asyncio.Event()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, args=["--disable-blink-features=AutomationControlled"])
        context = await browser.new_context(user_agent=HEADERS_UA, viewport={"width": 1366, "height": 900},
                                             locale="en-US")
        await context.add_init_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")

        saver = asyncio.create_task(autosave_task(stop_event))
        tasks = [scrape_one_headless(context, row, sem) for row in rows]
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Step 2 (headless browser)"):
            await coro

        stop_event.set()
        saver.cancel()
        await browser.close()

    save_step2()


def run_step2(rows):
    asyncio.run(run_step2_async(rows))


# ---------------------------------------------------------------------------------
# STEP 3 — headed browser, one at a time, you solve captcha, press Enter
# ---------------------------------------------------------------------------------

def run_step3(rows):
    step3_success = []
    step3_leftover = []

    if not rows:
        log("\n===== STEP 3: nothing left needing manual captcha solving. =====\n")
        return

    log(f"\n===== STEP 3: manual captcha solving — {len(rows)} articles =====")
    log("A browser window will open for each one.")
    log("  Solve the captcha in the window, then come back here and press [Enter] to continue.")
    log("  Type 's' + Enter to skip this one.")
    log("  Type 'q' + Enter to stop and save everything remaining for later.\n")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=STEP3_HEADLESS)
        context = browser.new_context(user_agent=HEADERS_UA, viewport={"width": 1366, "height": 900})

        for i, row in enumerate(rows):
            url, source = row["url"], row.get("source", "")
            log(f"\n[{i+1}/{len(rows)}] {source} — {url}")

            page = context.new_page()
            try:
                page.goto(url, timeout=BROWSER_TIMEOUT_MS)
            except Exception as e:
                log(f"   Could not load page ({type(e).__name__}) — you can still try solving it in the window.")

            choice = input("   [Enter=continue after solving / s=skip / q=quit] > ").strip().lower()

            if choice == "q":
                page.close()
                step3_leftover.append(row)
                step3_leftover.extend(rows[i + 1:])
                log(f"   Stopping manual review. {len(rows) - i - 1} remaining saved for later.")
                break
            elif choice == "s":
                page.close()
                step3_leftover.append(row)
                log("   Skipped.")
                continue
            else:
                try:
                    html = page.content()
                    fields = parse_fields(html, url, source, "browser_manual")
                    page.close()
                    if len(fields["article_text"]) < MIN_CONTENT_CHARS:
                        step3_leftover.append(row)
                        log("   Still couldn't extract enough content — saved to leftover.")
                    else:
                        step3_success.append(fields)
                        pd.DataFrame(step3_success).to_csv(STEP3_OUTPUT_CSV, index=False)
                        log("   Captured. Saved.")
                except Exception as e:
                    step3_leftover.append(row)
                    log(f"   Error extracting ({type(e).__name__}) — saved to leftover.")

        browser.close()

    if step3_success:
        pd.DataFrame(step3_success).to_csv(STEP3_OUTPUT_CSV, index=False)
    if step3_leftover:
        pd.DataFrame(step3_leftover).to_csv(STEP3_LEFTOVER_CSV, index=False)

    log(f"\nStep 3 done: {len(step3_success)} captured, {len(step3_leftover)} left unresolved.")


# ---------------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------------

def main():
    df = pd.read_csv(STEP1_QUEUE_CSV, sep=INPUT_SEP)
    df = df.dropna(subset=["url"])
    rows = df.to_dict(orient="records")
    log(f"Loaded {len(rows)} articles from {STEP1_QUEUE_CSV}")

    run_step2(rows)
    run_step3(list(step2_captcha_queue))

    log("\n===== ALL DONE =====")
    log(f"Step 2 success:     {STEP2_OUTPUT_CSV} ({len(step2_success)} articles)")
    log(f"Step 2 unresolved:  {STEP2_UNRESOLVED_CSV} ({len(step2_unresolved)} articles)")
    log(f"Step 3 success:     {STEP3_OUTPUT_CSV}")
    log(f"Step 3 leftover:    {STEP3_LEFTOVER_CSV}")
    log("\nMerge everything with your Step 1 success file when ready, e.g.:")
    log("  pd.concat([pd.read_csv('step1_successful_articles.csv', sep='\\t'),")
    log("             pd.read_csv('step2_scraped_articles.csv'),")
    log("             pd.read_csv('step3_manual_scraped_articles.csv')])")


if __name__ == "__main__":
    main()'''



"""
Merges Step 1 (requests) + Step 2 (headless browser) + Step 3 (manual captcha)
output files into a single final CSV.

Edit the filenames below if yours are named differently, then run:
    python merge_all.py
"""

import pandas as pd
import os

# ---- EDIT THESE IF YOUR FILENAMES / SEPARATORS ARE DIFFERENT -----------------
FILES = [
    {"path": "step1_successful_articles.csv", "sep": ","},   # change sep to "\t" if tab-separated
    {"path": "step2_scraped_articles.csv",    "sep": ","},
    {"path": "step3_manual_scraped_articles.csv", "sep": ","},
]

OUTPUT_FILE = "final_all_articles.csv"
# --------------------------------------------------------------------------

dfs = []
for f in FILES:
    if not os.path.exists(f["path"]):
        print(f"Skipping {f['path']} (not found)")
        continue
    df = pd.read_csv(f["path"], sep=f["sep"])
    print(f"{f['path']}: {len(df)} rows, columns = {df.columns.tolist()}")
    dfs.append(df)

if not dfs:
    print("No files found — check your filenames/paths above.")
else:
    merged = pd.concat(dfs, ignore_index=True)

    # drop exact duplicate URLs, keep first occurrence
    before = len(merged)
    merged = merged.drop_duplicates(subset=["url"], keep="first")
    after = len(merged)
    if before != after:
        print(f"Removed {before - after} duplicate URLs")

    merged.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(merged)} total articles -> {OUTPUT_FILE}")
    print(merged["source"].value_counts())