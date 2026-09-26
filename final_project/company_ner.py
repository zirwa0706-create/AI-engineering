"""Stock News Company NER + ticker matching."""
from pathlib import Path
import re
import pandas as pd
import spacy

INPUT_FILE = Path("data/clean_news_dataset.csv")
OUTPUT_FILE = Path("data/ner_news_dataset.csv")
REVIEW_FILE = Path("data/ner_review_required.csv")
REPORT_FILE = Path("data/ner_report.txt")
SPACY_MODEL = "en_core_web_sm"

COMPANIES = {
    "Apple": {"ticker":"AAPL", "aliases":["Apple","Apple Inc","Apple Inc."]},
    "Microsoft": {"ticker":"MSFT", "aliases":["Microsoft","Microsoft Corp","Microsoft Corporation"]},
    "NVIDIA": {"ticker":"NVDA", "aliases":["NVIDIA","Nvidia","NVIDIA Corp","NVIDIA Corporation"]},
    "Amazon": {"ticker":"AMZN", "aliases":["Amazon","Amazon.com","Amazon Inc","Amazon.com Inc"]},
    "Tesla": {"ticker":"TSLA", "aliases":["Tesla","Tesla Inc","Tesla Motors"]},
    "Meta": {"ticker":"META", "aliases":["Meta","Meta Platforms","Meta Platforms Inc","Facebook"]},
    "Alphabet": {"ticker":"GOOGL", "aliases":["Alphabet","Alphabet Inc","Google","Google LLC"]},
    "AMD": {"ticker":"AMD", "aliases":["AMD","Advanced Micro Devices","Advanced Micro Devices Inc"]},
    "Netflix": {"ticker":"NFLX", "aliases":["Netflix","Netflix Inc"]},
    "Intel": {"ticker":"INTC", "aliases":["Intel","Intel Corp","Intel Corporation"]},
}
SAVE_REVIEW_ROWS = True

def normalize_text(text):
    if pd.isna(text): return ""
    text = re.sub(r"[^a-z0-9\s.]", " ", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()

def find_alias_matches(title):
    title = normalize_text(title)
    matches = []
    for company, info in COMPANIES.items():
        for alias in info["aliases"]:
            a = normalize_text(alias)
            if a and re.search(r"\b" + re.escape(a) + r"\b", title):
                matches.append(company); break
    return matches

def find_ticker_in_title(title):
    text = str(title).upper() if not pd.isna(title) else ""
    for info in COMPANIES.values():
        if re.search(r"\b" + re.escape(info["ticker"]) + r"\b", text):
            return info["ticker"]
    return None

def identify_company(title, ner_entities):
    aliases = find_alias_matches(title)
    ticker = find_ticker_in_title(title)
    if len(aliases) == 1:
        c = aliases[0]
        return c, COMPANIES[c]["ticker"], "company_alias", "matched", ", ".join(aliases), ticker or ""
    if ticker:
        for c, info in COMPANIES.items():
            if info["ticker"] == ticker:
                return c, ticker, "ticker_match", "matched", ", ".join(aliases), ticker
    if len(aliases) > 1:
        return "", "", "multiple_matches", "review", ", ".join(aliases), ticker or ""
    for entity in ner_entities:
        e = normalize_text(entity)
        for c, info in COMPANIES.items():
            for alias in info["aliases"]:
                a = normalize_text(alias)
                if e == a or a in e or e in a:
                    return c, info["ticker"], "spacy_ner", "matched", c, ticker or ""
    return "", "", "unmatched", "review", "", ticker or ""

print("=" * 70)
print("STOCK NEWS COMPANY NER + TICKER MATCHING")
print("=" * 70)
print(f"Loading spaCy model: {SPACY_MODEL}")
try:
    nlp = spacy.load(SPACY_MODEL)
except OSError:
    print("\nERROR: spaCy model is not installed. Run:")
    print("python -m pip install spacy")
    print(f"python -m spacy download {SPACY_MODEL}")
    raise SystemExit(1)

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)
if "title" not in df.columns:
    raise ValueError("The input dataset does not contain a 'title' column.")

print(f"Input articles: {len(df):,}\n")
titles = df["title"].fillna("").astype(str).tolist()
print("Running named entity recognition...")

documents = nlp.pipe(titles, batch_size=64)
results = []
for i, (title, doc) in enumerate(zip(titles, documents), 1):
    orgs = [e.text.strip() for e in doc.ents if e.label_ == "ORG"]
    results.append((*identify_company(title, orgs), "; ".join(orgs)))
    if i % 500 == 0 or i == len(df): print(f"Processed: {i:,}/{len(df):,}")

cols = ["ner_company","ner_ticker","ner_method","ner_status","ner_candidates","ticker_mentioned_in_title","ner_organizations"]
for j, col in enumerate(cols): df[col] = [r[j] for r in results]

if "ticker_query" in df.columns:
    df["ticker_query"] = df["ticker_query"].fillna("").astype(str).str.upper().str.strip()
else:
    df["ticker_query"] = ""
df["ticker_agrees"] = (df["ticker_query"] != "") & (df["ner_ticker"] != "") & (df["ticker_query"] == df["ner_ticker"])

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
review = df[df["ner_status"] == "review"].copy()
if SAVE_REVIEW_ROWS: review.to_csv(REVIEW_FILE, index=False, encoding="utf-8-sig")

matched = int((df["ner_status"] == "matched").sum())
review_count = len(df) - matched
report = ["="*70, "STOCK NEWS COMPANY NER REPORT", "="*70, "",
          f"Input articles:          {len(df):,}", f"Matched articles:       {matched:,}",
          f"Review required:        {review_count:,}", f"Match rate:              {matched/len(df)*100:.2f}%" if len(df) else "Match rate:              0.00%", "",
          "MATCHING METHODS", "-"*70]
report += [f"{k}: {v:,}" for k,v in df["ner_method"].value_counts().items()]
report += ["", "ARTICLES BY NER TICKER", "-"*70]
report += [f"{k}: {v:,}" for k,v in df.loc[df["ner_ticker"] != "", "ner_ticker"].value_counts().items()]
report += ["", "SCRAPER TICKER VS NER TICKER", "-"*70]
comp = df[(df["ticker_query"] != "") & (df["ner_ticker"] != "")]
agree = int(comp["ticker_agrees"].sum())
report += [f"Comparable rows:        {len(comp):,}", f"Agreements:             {agree:,}", f"Agreement rate:         {agree/len(comp)*100:.2f}%" if len(comp) else "Agreement rate:         0.00%", "",
           "OUTPUT FILES", "-"*70, f"NER dataset:            {OUTPUT_FILE}", f"Review dataset:         {REVIEW_FILE}", f"Report:                 {REPORT_FILE}"]
REPORT_FILE.write_text("\n".join(report), encoding="utf-8")
print("\n".join(report))
print("\n" + "="*70 + "\nNER STEP COMPLETE\n" + "="*70)
