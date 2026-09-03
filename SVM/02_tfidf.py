import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz


# ============================================================
# SETTINGS
# ============================================================

TRAIN_FILE = "train_data.csv"
TEST_FILE = "test_data.csv"

TRAIN_TFIDF_FILE = "tfidf_train.npz"
TEST_TFIDF_FILE = "tfidf_test.npz"

VECTORIZER_FILE = "tfidf_vectorizer.pkl"
VOCABULARY_FILE = "training_vocabulary.csv"


# ============================================================
# 1. LOAD DATA
# ============================================================

train_data = pd.read_csv(TRAIN_FILE)
test_data = pd.read_csv(TEST_FILE)


print("=" * 60)
print("DATA LOADED")
print("=" * 60)

print("Training articles:", len(train_data))
print("Testing articles:", len(test_data))


# ============================================================
# 2. CHECK REQUIRED COLUMN
# ============================================================

if "Cleaned_Title" not in train_data.columns:
    raise ValueError(
        "'Cleaned_Title' column not found in train_data.csv."
    )

if "Cleaned_Title" not in test_data.columns:
    raise ValueError(
        "'Cleaned_Title' column not found in test_data.csv."
    )


# ============================================================
# 3. REMOVE ANY MISSING TITLES
# ============================================================

train_data = train_data.dropna(
    subset=["Cleaned_Title"]
).copy()

test_data = test_data.dropna(
    subset=["Cleaned_Title"]
).copy()


train_data["Cleaned_Title"] = (
    train_data["Cleaned_Title"]
    .astype(str)
)

test_data["Cleaned_Title"] = (
    test_data["Cleaned_Title"]
    .astype(str)
)


# ============================================================
# 4. CREATE TF-IDF VECTORIZER
# ============================================================

vectorizer = TfidfVectorizer(

    # Remove common English stopwords
    stop_words="english",

    # Ignore features appearing in only one document
    min_df=2,

    # Ignore extremely common features
    max_df=0.95,

    # Use single words and two-word phrases
    ngram_range=(1, 2),

    # Keep tokens containing at least one letter.
    # Removes pure numbers such as:
    # 00, 000, 123
    #
    # Keeps:
    # ai, 5g, 100m, q3, 10bn

    token_pattern=r"(?u)\b(?=\w*[a-zA-Z])\w+\b"
)


# ============================================================
# 5. FIT ON TRAINING DATA ONLY
# ============================================================

print("\n" + "=" * 60)
print("CREATING TRAINING TF-IDF")
print("=" * 60)


X_train = vectorizer.fit_transform(
    train_data["Cleaned_Title"]
)


# ============================================================
# 6. TRANSFORM TEST DATA
# ============================================================

X_test = vectorizer.transform(
    test_data["Cleaned_Title"]
)


# ============================================================
# 7. GET VOCABULARY
# ============================================================

vocabulary = vectorizer.get_feature_names_out()


# ============================================================
# 8. DISPLAY INFORMATION
# ============================================================

print("\nTF-IDF CREATED SUCCESSFULLY!")

print("\nTraining TF-IDF shape:")
print(X_train.shape)

print("\nTesting TF-IDF shape:")
print(X_test.shape)

print("\nNumber of features:")
print(len(vocabulary))


# ============================================================
# 9. DISPLAY VOCABULARY
# ============================================================

print("\nFirst 50 vocabulary features:")

for feature in vocabulary[:50]:
    print(feature)


# ============================================================
# 10. SAVE TF-IDF MATRICES
# ============================================================

save_npz(
    TRAIN_TFIDF_FILE,
    X_train
)

save_npz(
    TEST_TFIDF_FILE,
    X_test
)


# ============================================================
# 11. SAVE VECTORIZER
# ============================================================

joblib.dump(
    vectorizer,
    VECTORIZER_FILE
)


# ============================================================
# 12. SAVE VOCABULARY
# ============================================================

vocabulary_df = pd.DataFrame({
    "Feature": vocabulary
})

vocabulary_df.to_csv(
    VOCABULARY_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 13. SHOW SAMPLE TF-IDF FEATURES
# ============================================================

print("\n" + "=" * 60)
print("SAMPLE TF-IDF FEATURES")
print("=" * 60)


number_of_examples = min(5, X_train.shape[0])

for i in range(number_of_examples):

    print("\n" + "-" * 60)

    print("Title:")
    print(train_data["Title"].iloc[i])

    print("\nCategory:")
    print(train_data["Category"].iloc[i])

    print("\nTF-IDF Features:")

    row = X_train[i]

    feature_indices = row.nonzero()[1]

    for index in feature_indices:

        feature = vocabulary[index]
        value = row[0, index]

        print(
            f"{feature:30} -> {value:.4f}"
        )


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("TF-IDF STAGE COMPLETE")
print("=" * 60)

print("\nFiles created:")

print(TRAIN_TFIDF_FILE)
print(TEST_TFIDF_FILE)
print(VECTORIZER_FILE)
print(VOCABULARY_FILE)