import pandas as pd

from langdetect import detect, DetectorFactory, LangDetectException
from sklearn.model_selection import train_test_split


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = "english_articles_cleaned.csv"

TRAIN_FILE = "train_data.csv"
TEST_FILE = "test_data.csv"

TEST_SIZE = 0.20
RANDOM_STATE = 42


# Make language detection reproducible
DetectorFactory.seed = RANDOM_STATE


# ============================================================
# LANGUAGE DETECTION FUNCTION
# ============================================================

def is_english(text):
    """
    Returns True if langdetect identifies the text as English.
    Returns False if detection fails.
    """

    try:
        language = detect(text)
        return language == "en"

    except LangDetectException:
        return False


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("DATA LOADED")
print("=" * 60)

print("Original number of articles:", len(df))
print("Columns:", list(df.columns))


# ============================================================
# 2. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = ["Title", "Category"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Required column '{column}' was not found."
        )


# ============================================================
# 3. REMOVE MISSING VALUES
# ============================================================

df = df.dropna(
    subset=["Title", "Category"]
).copy()


# ============================================================
# 4. CONVERT TO CLEAN STRINGS
# ============================================================

df["Title"] = (
    df["Title"]
    .astype(str)
    .str.strip()
)

df["Category"] = (
    df["Category"]
    .astype(str)
    .str.strip()
)


# ============================================================
# 5. REMOVE EMPTY VALUES
# ============================================================

df = df[
    (df["Title"] != "") &
    (df["Category"] != "")
].copy()


print("\nAfter removing missing/empty values:", len(df))


# ============================================================
# 6. REMOVE DUPLICATE TITLES
# ============================================================

before_duplicates = len(df)

# Case-insensitive duplicate detection
df["Title_Normalized"] = df["Title"].str.lower().str.strip()

df = df.drop_duplicates(
    subset=["Title_Normalized"],
    keep="first"
).copy()

duplicates_removed = before_duplicates - len(df)

print("Duplicate titles removed:", duplicates_removed)
print("Articles after duplicate removal:", len(df))


# ============================================================
# 7. DETECT ENGLISH TITLES
# ============================================================

print("\nDetecting English titles...")
print("This may take some time...\n")

df["Is_English"] = df["Title"].apply(is_english)

before_language_filter = len(df)

df = df[
    df["Is_English"] == True
].copy()

non_english_removed = before_language_filter - len(df)

print("Non-English titles removed:", non_english_removed)
print("English articles remaining:", len(df))


# ============================================================
# 8. CREATE CLEANED_TITLE
# ============================================================

# Keep Title as the original title for inspection.
# Cleaned_Title is the version used by TF-IDF.

df["Cleaned_Title"] = (
    df["Title"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)


# ============================================================
# 9. REMOVE TEMPORARY COLUMNS
# ============================================================

df = df.drop(
    columns=[
        "Title_Normalized",
        "Is_English"
    ]
)


# ============================================================
# 10. CHECK CATEGORY COUNTS
# ============================================================

print("\n" + "=" * 60)
print("CATEGORY DISTRIBUTION")
print("=" * 60)

category_counts = df["Category"].value_counts()

print(category_counts)


# ============================================================
# 11. CHECK IF STRATIFICATION IS POSSIBLE
# ============================================================

smallest_class_count = category_counts.min()

if smallest_class_count < 2:
    raise ValueError(
        "\nAt least one category has fewer than 2 articles.\n"
        "A stratified train/test split cannot be performed."
    )


# ============================================================
# 12. TRAIN / TEST SPLIT
# ============================================================

train_data, test_data = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df["Category"]
)


# Reset indexes
train_data = train_data.reset_index(drop=True)
test_data = test_data.reset_index(drop=True)


# ============================================================
# 13. SAFETY CHECK FOR OVERLAPPING TITLES
# ============================================================

train_titles = set(
    train_data["Title"].str.lower().str.strip()
)

test_titles = set(
    test_data["Title"].str.lower().str.strip()
)

overlap = train_titles.intersection(test_titles)

if len(overlap) > 0:
    raise ValueError(
        f"ERROR: {len(overlap)} duplicate titles exist "
        "in both training and testing data."
    )

print("\nSafety check passed!")
print("No duplicate titles overlap between train and test.")


# ============================================================
# 14. SAVE FILES
# ============================================================

train_data.to_csv(
    TRAIN_FILE,
    index=False,
    encoding="utf-8-sig"
)

test_data.to_csv(
    TEST_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 15. FINAL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("TRAIN / TEST SPLIT COMPLETE")
print("=" * 60)

print("Training articles:", len(train_data))
print("Testing articles:", len(test_data))


print("\nTRAINING CATEGORY DISTRIBUTION:")
print(train_data["Category"].value_counts())


print("\nTESTING CATEGORY DISTRIBUTION:")
print(test_data["Category"].value_counts())


print("\nFiles created:")
print(TRAIN_FILE)
print(TEST_FILE)

print("\nPROGRAM FINISHED SUCCESSFULLY!")