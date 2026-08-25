"""
=================================================================================
 DATA DIAGNOSTIC — run this BEFORE cleaning to see exactly what's wrong
=================================================================================
Reads your merged articles CSV and checks every row for common problems:
  - missing / empty values
  - duplicate URLs, duplicate titles, duplicate article text
  - content that's too short (extraction likely failed) or oddly long
  - leftover HTML tags in text fields
  - encoding garble (mojibake, e.g. "â€™" instead of an apostrophe)
  - leftover boilerplate (cookie banners, "enable javascript", captcha text
    that slipped through as if it were real content)
  - unparseable / out-of-range published dates
  - suspicious author values (empty, a URL, way too long, etc.)
  - repeated identical titles within the same source (usually means the
    scraper silently grabbed the homepage/section title instead of the
    actual article for several rows)

Produces:
  1. A printed summary you can read straight in the terminal.
  2. diagnostic_report.txt        — same summary, saved to a file.
  3. flagged_rows_for_review.csv  — every problem row + WHICH issues it has,
                                     so you (or a cleaning script) can act on
                                     them without re-scanning everything.

Run:  python diagnose_data.py
=================================================================================
"""

'''import re
import sys
import pandas as pd

# =================================================================================
# CONFIG — EDIT THIS SECTION ONLY
# =================================================================================

INPUT_CSV = "final_all_articles_clean.csv"
REPORT_TXT = "diagnostic_report.txt"
FLAGGED_CSV = "flagged_rows_for_review.csv"

MIN_CONTENT_CHARS = 200          # below this = "too short" flag
MAX_CONTENT_CHARS = 50000        # above this = "suspiciously long" flag (nav/boilerplate got scraped too)
MIN_TITLE_CHARS = 8
MAX_AUTHOR_CHARS = 100           # longer than this = probably not a real author field
DATE_MIN = "2000-01-01"          # published dates before this are treated as broken
DATE_MAX_DAYS_IN_FUTURE = 2      # published dates more than this many days ahead of "now" are broken

BOILERPLATE_PHRASES = [
    "enable javascript", "cookies to continue", "accept all cookies", "cookie policy",
    "subscribe to continue reading", "sign in to continue", "please verify you are human",
    "captcha", "are you a robot", "unusual traffic", "checking your browser",
    "403 forbidden", "access denied", "page not found", "this content is not available",
]

MOJIBAKE_PATTERNS = ["â€™", "â€œ", "â€", "Ã©", "Ã¨", "Ã¯", "â€“", "â€”", "\ufffd"]

# =================================================================================
# END CONFIG
# =================================================================================


def pct(n, total):
    return f"{n} ({n/total*100:.1f}%)" if total else f"{n} (0%)"


def main():
    try:
        df = pd.read_csv(INPUT_CSV)
    except FileNotFoundError:
        print(f"Couldn't find {INPUT_CSV} — check the filename/path at the top of this script.")
        sys.exit(1)

    total = len(df)
    issues = {i: [] for i in df.index}   # row index -> list of issue tags
    lines = []

    def log(msg):
        print(msg)
        lines.append(msg)

    def flag(mask, tag):
        """mask: boolean Series aligned to df.index"""
        for idx in df.index[mask]:
            issues[idx].append(tag)
        return int(mask.sum())

    log("=" * 80)
    log(f"DIAGNOSTIC REPORT — {INPUT_CSV}")
    log("=" * 80)
    log(f"Total rows: {total}")
    log(f"Columns: {df.columns.tolist()}\n")

    expected_cols = ["source", "url", "title", "author", "published_date", "article_text"]
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        log(f"!! MISSING EXPECTED COLUMNS: {missing_cols} — some checks below will be skipped.\n")

    # ---------------------------------------------------------------- missing/empty
    log("-" * 80)
    log("MISSING / EMPTY VALUES")
    log("-" * 80)
    for col in expected_cols:
        if col not in df.columns:
            continue
        null_mask = df[col].isna()
        empty_mask = df[col].fillna("").astype(str).str.strip().eq("") & ~null_mask
        n_null = flag(null_mask, f"missing_{col}")
        n_empty = flag(empty_mask, f"empty_{col}")
        log(f"  {col:<16} null: {pct(n_null, total):<16} empty-string: {pct(n_empty, total)}")

    # ---------------------------------------------------------------- duplicates
    log("\n" + "-" * 80)
    log("DUPLICATES")
    log("-" * 80)
    if "url" in df.columns:
        dup_url = df.duplicated(subset=["url"], keep="first")
        n = flag(dup_url, "duplicate_url")
        log(f"  Duplicate URLs (keeping first occurrence): {pct(n, total)}")
    if "title" in df.columns:
        dup_title = df.duplicated(subset=["title"], keep=False) & df["title"].fillna("").str.strip().ne("")
        n = flag(dup_title, "duplicate_title")
        log(f"  Rows sharing an identical title with >=1 other row: {pct(n, total)}")
    if "article_text" in df.columns:
        dup_text = df.duplicated(subset=["article_text"], keep=False) & df["article_text"].fillna("").str.len().gt(50)
        n = flag(dup_text, "duplicate_content")
        log(f"  Rows sharing identical article_text with >=1 other row: {pct(n, total)}")

    # ---------------------------------------------------------------- content length
    log("\n" + "-" * 80)
    log("CONTENT LENGTH")
    log("-" * 80)
    if "article_text" in df.columns:
        lengths = df["article_text"].fillna("").str.len()
        log(f"  min={lengths.min()}  max={lengths.max()}  mean={lengths.mean():.0f}  median={lengths.median():.0f}")
        n_short = flag(lengths.lt(MIN_CONTENT_CHARS), "content_too_short")
        n_long = flag(lengths.gt(MAX_CONTENT_CHARS), "content_too_long")
        log(f"  Too short (<{MIN_CONTENT_CHARS} chars): {pct(n_short, total)}")
        log(f"  Suspiciously long (>{MAX_CONTENT_CHARS} chars): {pct(n_long, total)}")

    if "title" in df.columns:
        title_lens = df["title"].fillna("").str.len()
        n_short_title = flag(title_lens.lt(MIN_TITLE_CHARS), "title_too_short")
        log(f"  Titles under {MIN_TITLE_CHARS} chars (likely broken extraction): {pct(n_short_title, total)}")

    # ---------------------------------------------------------------- leftover HTML
    log("\n" + "-" * 80)
    log("LEFTOVER HTML TAGS")
    log("-" * 80)
    html_re = re.compile(r"<[a-zA-Z/][^>]{0,30}>")
    for col in ["title", "article_text"]:
        if col not in df.columns:
            continue
        mask = df[col].fillna("").str.contains(html_re)
        n = flag(mask, f"html_tags_in_{col}")
        log(f"  {col}: {pct(n, total)}")

    # ---------------------------------------------------------------- encoding garble
    log("\n" + "-" * 80)
    log("ENCODING ISSUES (mojibake)")
    log("-" * 80)
    mojibake_re = re.compile("|".join(re.escape(p) for p in MOJIBAKE_PATTERNS))
    for col in ["title", "article_text", "author"]:
        if col not in df.columns:
            continue
        mask = df[col].fillna("").str.contains(mojibake_re)
        n = flag(mask, f"encoding_issue_{col}")
        log(f"  {col}: {pct(n, total)}")

    # ---------------------------------------------------------------- boilerplate content
    log("\n" + "-" * 80)
    log("LEFTOVER BOILERPLATE / BLOCKED-PAGE TEXT")
    log("-" * 80)
    if "article_text" in df.columns:
        boiler_re = re.compile("|".join(re.escape(p) for p in BOILERPLATE_PHRASES), re.I)
        mask = df["article_text"].fillna("").str.contains(boiler_re)
        n = flag(mask, "boilerplate_content")
        log(f"  article_text contains cookie/captcha/blocked-page language: {pct(n, total)}")

    # ---------------------------------------------------------------- author sanity
    log("\n" + "-" * 80)
    log("AUTHOR FIELD ISSUES")
    log("-" * 80)
    if "author" in df.columns:
        auth = df["author"].fillna("")
        n_long = flag(auth.str.len().gt(MAX_AUTHOR_CHARS), "author_too_long")
        n_url = flag(auth.str.contains(r"https?://", regex=True), "author_looks_like_url")
        n_numeric = flag(auth.str.strip().str.match(r"^\d+$"), "author_numeric_only")
        log(f"  Author field over {MAX_AUTHOR_CHARS} chars (probably grabbed wrong element): {pct(n_long, total)}")
        log(f"  Author field contains a URL: {pct(n_url, total)}")
        log(f"  Author field is just digits: {pct(n_numeric, total)}")

    # ---------------------------------------------------------------- date sanity
    log("\n" + "-" * 80)
    log("PUBLISHED DATE ISSUES")
    log("-" * 80)
    if "published_date" in df.columns:
        parsed = pd.to_datetime(df["published_date"], errors="coerce", utc=True)
        n_unparseable = flag(parsed.isna() & df["published_date"].fillna("").str.strip().ne(""), "date_unparseable")
        now = pd.Timestamp.now(tz="UTC")
        too_old = parsed.notna() & (parsed < pd.Timestamp(DATE_MIN, tz="UTC"))
        too_future = parsed.notna() & (parsed > now + pd.Timedelta(days=DATE_MAX_DAYS_IN_FUTURE))
        n_old = flag(too_old, "date_before_2000")
        n_future = flag(too_future, "date_in_future")
        log(f"  Unparseable date strings: {pct(n_unparseable, total)}")
        log(f"  Dates before {DATE_MIN}: {pct(n_old, total)}")
        log(f"  Dates more than {DATE_MAX_DAYS_IN_FUTURE} day(s) in the future: {pct(n_future, total)}")
        log(f"  NOTE: multiple date FORMATS are expected (requests/browser/feed all format")
        log(f"  dates differently) — that's a normalize-in-cleaning issue, not itself an error.")

    # ---------------------------------------------------------------- repeated title per source
    log("\n" + "-" * 80)
    log("SUSPECTED FALLBACK EXTRACTION (same title repeated many times per source)")
    log("-" * 80)
    if "title" in df.columns and "source" in df.columns:
        counts = df.groupby(["source", "title"]).size().reset_index(name="n")
        suspects = counts[(counts["n"] >= 3) & (counts["title"].str.strip().ne(""))]
        if len(suspects):
            merged = df.merge(suspects[["source", "title"]], on=["source", "title"], how="inner")
            mask = df.index.isin(merged.index)
            n = flag(pd.Series(mask, index=df.index), "repeated_title_same_source")
            log(f"  Rows likely affected: {pct(n, total)}")
            log(f"  Worst offenders (source, title, count):")
            for _, r in suspects.sort_values("n", ascending=False).head(10).iterrows():
                log(f"    [{r['n']:>3}x] {r['source']:<25} {r['title'][:60]}")
        else:
            log("  None found.")

    # ---------------------------------------------------------------- scrape method / status breakdown
    log("\n" + "-" * 80)
    log("SCRAPE METHOD / STATUS BREAKDOWN")
    log("-" * 80)
    if "scrape_method" in df.columns:
        log("  scrape_method:")
        for k, v in df["scrape_method"].fillna("(missing)").value_counts().items():
            log(f"    {k:<20} {pct(v, total)}")
    if "status" in df.columns:
        log("  status:")
        for k, v in df["status"].fillna("(missing)").value_counts().items():
            log(f"    {k:<20} {pct(v, total)}")

    # ---------------------------------------------------------------- source coverage
    log("\n" + "-" * 80)
    log("PER-SOURCE ARTICLE COUNT (top/bottom 10)")
    log("-" * 80)
    if "source" in df.columns:
        counts = df["source"].value_counts()
        log("  Top 10:")
        for s, c in counts.head(10).items():
            log(f"    {s:<35} {c}")
        log("  Bottom 10:")
        for s, c in counts.tail(10).items():
            log(f"    {s:<35} {c}")

    # ---------------------------------------------------------------- final tally + save
    df["issues"] = [", ".join(v) for v in issues.values()]
    flagged = df[df["issues"] != ""].copy()

    log("\n" + "=" * 80)
    log(f"TOTAL ROWS WITH AT LEAST ONE FLAG: {pct(len(flagged), total)}")
    log(f"TOTAL ROWS CLEAN (no flags at all): {pct(total - len(flagged), total)}")
    log("=" * 80)

    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    flagged.to_csv(FLAGGED_CSV, index=False)

    print(f"\nSaved full report -> {REPORT_TXT}")
    print(f"Saved flagged rows -> {FLAGGED_CSV}  ({len(flagged)} rows, with an 'issues' column"
          f" listing every problem found per row)")


if __name__ == "__main__":
    main()'''


"""
=================================================================================
 CLEAN_DATA — fixes the issues found by diagnose_data.py
=================================================================================
What this does, and why:

1. SOURCE CORRECTION
   The "source" label can be wrong (Google News fallback sometimes attached
   the wrong source name to a URL). The URL itself is trustworthy, so for
   every domain we find the MOST COMMON source label already used for that
   domain in your data, and re-assign that label to every row with that
   domain. This self-corrects the minority of mislabeled rows using the
   majority-correct ones, with no external domain dictionary needed.

2. REMOVE BLOCKED/CAPTCHA PAGES SAVED AS "ARTICLES"
   A title that repeats 3+ times for the same source is never a real
   headline — combined with known block-page language ("Attention
   Required", "Are you a robot", etc.), these rows get removed entirely
   (not fixed, since there's no real article content to recover) and
   logged separately so nothing just silently vanishes.

3. NORMALIZE PUBLISHED DATES
   Your 3 scrape methods each produced dates in different formats. This
   parses all of them flexibly and rewrites them into one consistent
   ISO 8601 format. Nothing gets dropped for an unparseable date — it's
   just left as-is and logged, since a messy date isn't a reason to lose
   an entire article.

4. STRIP LEFTOVER HTML TAGS
   From title and article_text.

5. FIX MISSING AUTHORS (16.5% of rows)
   You're already short on data, so rows are NOT dropped for missing
   author. Instead: (a) try to recover it from a "By NAME" pattern in the
   first part of the article text, since many extractions missed the
   dedicated author element but the byline is still in the visible text;
   (b) whatever's still missing gets filled with "Unknown" instead of
   being left null.

6. DUPLICATES — left untouched, as requested.

Produces:
  - final_all_articles_clean.csv   (the cleaned dataset)
  - removed_blocked_pages.csv      (rows removed in step 2, for audit)
  - source_corrections_log.csv     (every row whose source label changed)
  - cleaning_report.txt            (summary of everything that happened)
=================================================================================
"""

'''import re
import html as html_module
from urllib.parse import urlparse

import pandas as pd

# =================================================================================
# CONFIG
# =================================================================================

INPUT_CSV = "final_all_articles.csv"
OUTPUT_CSV = "final_all_articles_clean.csv"
REMOVED_BLOCKED_CSV = "removed_blocked_pages.csv"
SOURCE_CORRECTIONS_CSV = "source_corrections_log.csv"
REPORT_TXT = "cleaning_report.txt"

REPEATED_TITLE_THRESHOLD = 3   # same title appearing >= this many times per source = suspicious

BLOCK_TITLE_KEYWORDS = [
    "robot", "attention required", "access restricted", "restricted access",
    "human verification", "verification required", "access issue", "cloudflare",
    "automatisé", "automated", "bot detected", "unusual traffic", "just a moment",
    "checking your browser", "please verify", "403 forbidden", "forbidden",
    "access denied", "captcha", "are you human", "on tradingview",
]

BOILERPLATE_CONTENT_KEYWORDS = [
    "enable javascript", "cookies to continue", "accept all cookies", "cookie policy",
    "subscribe to continue reading", "sign in to continue", "please verify you are human",
    "captcha", "are you a robot", "unusual traffic", "checking your browser",
    "403 forbidden", "access denied",
]

# =================================================================================
# END CONFIG
# =================================================================================


def log_lines():
    lines = []
    def _log(msg):
        print(msg)
        lines.append(msg)
    return _log, lines


def extract_domain(url):
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else netloc
    except Exception:
        return ""


def strip_html(text):
    if not isinstance(text, str) or not text:
        return text
    text = html_module.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fix_mojibake(text):
    """Common fix for UTF-8 text that got decoded as Latin-1 somewhere upstream."""
    if not isinstance(text, str) or not text:
        return text
    try:
        fixed = text.encode("latin1").decode("utf-8")
        # only accept the fix if it actually removed the tell-tale garble chars
        if "Ã" in text or "â€" in text:
            return fixed
        return text
    except (UnicodeDecodeError, UnicodeEncodeError):
        return text


AUTHOR_RECOVERY_RE = re.compile(
    r"\bby\s+([A-Z][a-zA-Z.'\-]+(?:\s+[A-Z][a-zA-Z.'\-]+){0,3})\b"
)


def recover_author_from_text(text):
    if not isinstance(text, str):
        return None
    snippet = text[:400]
    m = AUTHOR_RECOVERY_RE.search(snippet)
    if m:
        candidate = m.group(1).strip()
        if 2 <= len(candidate.split()) <= 4 and len(candidate) < 60:
            return candidate
    return None


def parse_date_flexible(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = pd.to_datetime(value, errors="raise", utc=True)
        return dt.isoformat()
    except Exception:
        pass
    # last resort: pull the first ISO-like or Month-DD-YYYY pattern out of noisy strings
    m = re.search(r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2})?", value)
    if m:
        try:
            return pd.to_datetime(m.group(0), utc=True).isoformat()
        except Exception:
            pass
    return None


def main():
    log, lines = log_lines()

    df = pd.read_csv(INPUT_CSV)
    total_before = len(df)
    log("=" * 80)
    log(f"CLEANING — {INPUT_CSV}  ({total_before} rows)")
    log("=" * 80)

    # ---------------------------------------------------------------- 1. SOURCE CORRECTION
    log("\n[1/6] Correcting source labels using URL domain majority vote...")
    df["_domain"] = df["url"].apply(extract_domain)
    majority_source = (
        df.groupby("_domain")["source"]
        .agg(lambda s: s.value_counts().idxmax())
        .to_dict()
    )
    df["_corrected_source"] = df["_domain"].map(majority_source)
    mismatches = df[df["source"] != df["_corrected_source"]][
        ["source", "_corrected_source", "_domain", "url"]
    ].rename(columns={"source": "original_source", "_corrected_source": "corrected_source"})

    n_corrected = len(mismatches)
    if n_corrected:
        mismatches.to_csv(SOURCE_CORRECTIONS_CSV, index=False)
    df["source"] = df["_corrected_source"]
    log(f"   Corrected {n_corrected} rows ({n_corrected/total_before*100:.1f}%). "
        f"Details saved to {SOURCE_CORRECTIONS_CSV}" if n_corrected else "   No mismatches found.")

    # ---------------------------------------------------------------- 2. REMOVE BLOCKED PAGES
    log("\n[2/6] Detecting & removing blocked/captcha pages saved as articles...")
    title_counts = df.groupby(["source", "title"])["title"].transform("count")
    repeated = title_counts >= REPEATED_TITLE_THRESHOLD

    title_lower = df["title"].fillna("").str.lower()
    text_lower = df["article_text"].fillna("").str.lower()
    source_lower = df["source"].fillna("").str.lower().str.strip()

    title_kw_match = title_lower.apply(lambda t: any(kw in t for kw in BLOCK_TITLE_KEYWORDS))
    content_kw_match = text_lower.apply(lambda t: any(kw in t for kw in BOILERPLATE_CONTENT_KEYWORDS))
    title_equals_source = title_lower.str.strip() == source_lower

    is_blocked = repeated & (title_kw_match | content_kw_match | title_equals_source)

    removed = df[is_blocked].drop(columns=["_domain", "_corrected_source"])
    kept = df[~is_blocked].copy()

    if len(removed):
        removed.to_csv(REMOVED_BLOCKED_CSV, index=False)
    log(f"   Removed {len(removed)} rows ({len(removed)/total_before*100:.1f}%) — "
        f"saved to {REMOVED_BLOCKED_CSV}" if len(removed) else "   None found.")
    df = kept

    # ---------------------------------------------------------------- 3. NORMALIZE DATES
    log("\n[3/6] Normalizing published dates to ISO 8601...")
    parsed = df["published_date"].apply(parse_date_flexible)
    n_before_missing = df["published_date"].isna().sum()
    n_now_parsed = parsed.notna().sum()
    n_still_unparsed = (parsed.isna() & df["published_date"].notna()).sum()
    df["published_date"] = parsed
    log(f"   Successfully normalized: {n_now_parsed}/{len(df)}")
    log(f"   Still unparseable (left as null, rows kept): {n_still_unparsed}")

    # ---------------------------------------------------------------- 4. STRIP HTML
    log("\n[4/6] Stripping leftover HTML tags + fixing encoding garble...")
    for col in ["title", "article_text"]:
        df[col] = df[col].apply(strip_html).apply(fix_mojibake)
    log("   Done (title, article_text).")

    # ---------------------------------------------------------------- 5. AUTHOR RECOVERY / FILL
    log("\n[5/6] Recovering / filling missing authors...")
    n_missing_before = df["author"].isna().sum()

    missing_mask = df["author"].isna()
    recovered = df.loc[missing_mask, "article_text"].apply(recover_author_from_text)
    n_recovered = recovered.notna().sum()
    df.loc[missing_mask, "author"] = recovered

    # also clean up clearly-broken author values (URLs / excessively long) -> Unknown
    bad_author = df["author"].fillna("").astype(str)
    is_url = bad_author.str.contains(r"https?://", regex=True)
    is_too_long = bad_author.str.len() > 100
    df.loc[is_url | is_too_long, "author"] = None

    still_missing = df["author"].isna()
    n_filled_unknown = still_missing.sum()
    df.loc[still_missing, "author"] = "Unknown"

    log(f"   Missing before: {n_missing_before}")
    log(f"   Recovered from article text: {n_recovered}")
    log(f"   Filled with 'Unknown': {n_filled_unknown}")

    # ---------------------------------------------------------------- 6. DUPLICATES
    log("\n[6/6] Duplicates: left untouched (as requested).")

    # ---------------------------------------------------------------- save
    df = df.drop(columns=["_domain", "_corrected_source"], errors="ignore")
    df.to_csv(OUTPUT_CSV, index=False)

    log("\n" + "=" * 80)
    log(f"BEFORE: {total_before} rows")
    log(f"AFTER:  {len(df)} rows  ({len(removed)} removed as blocked pages)")
    log(f"Saved cleaned data -> {OUTPUT_CSV}")
    log("=" * 80)

    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()'''





"""
Drops rows where title is missing, fills any remaining missing values
(published_date, author, etc.) with "Unknown", and overwrites
final_all_articles_clean.csv in place.

A timestamped backup of the original file is kept automatically, just in
case you want to undo this.

Run:  python fix_title_and_missing.py
"""

import shutil
from datetime import datetime

import pandas as pd

FILE = "final_all_articles_clean.csv"

# ---- backup first, always ----
backup_name = f"final_all_articles_clean.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
shutil.copy(FILE, backup_name)
print(f"Backup saved -> {backup_name}")

df = pd.read_csv(FILE)
before = len(df)

# ---- drop rows with missing/empty title ----
title_missing = df["title"].isna() | df["title"].astype(str).str.strip().eq("")
n_dropped = title_missing.sum()
df = df[~title_missing].copy()

# ---- fill every remaining missing value (any column) with "Unknown" ----
n_filled = df.isna().sum().sum()
df = df.fillna("Unknown")

df.to_csv(FILE, index=False)

print(f"Before: {before} rows")
print(f"Dropped (missing title): {n_dropped} rows")
print(f"After: {len(df)} rows")
print(f"Filled {n_filled} missing values across all columns with 'Unknown'")
print(f"Saved -> {FILE}")