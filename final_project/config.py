from pathlib import Path

START_DATE = "2024-01-01"
END_DATE = "2025-12-31"

COMPANIES = {
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "NVIDIA": "NVDA",
    "Amazon": "AMZN",
    "Tesla": "TSLA",
    "Meta": "META",
    "Alphabet": "GOOGL",
    "AMD": "AMD",
    "Netflix": "NFLX",
    "Intel": "INTC",
}

MAX_WORKERS = 6
MIN_DELAY = 0.5
MAX_DELAY = 1.5
REQUEST_TIMEOUT = 20
MAX_RETRIES = 3

GOOGLE_QUERIES_PER_COMPANY = [
    "{company} stock",
    "{company} shares",
    "{company} earnings",
    "{company} revenue",
    "{company} acquisition",
    "{company} announcement",
]

MAX_ITEMS_PER_QUERY = 100

DATA_DIR = Path("data")
RAW_FILE = DATA_DIR / "raw_news.csv"
CLEAN_FILE = DATA_DIR / "news_dataset.csv"
FAILED_FILE = DATA_DIR / "failed_requests.csv"
PROGRESS_FILE = DATA_DIR / "progress.json"
