# ============================================================
# ARTICLE TITLE CLUSTERING USING K-MEANS
# ============================================================
#
# Dataset:
# 5,000 news articles containing:
#   - title
#   - url
#   - category
#
# The category column is NOT used to train K-Means.
# It is only used afterward for analysis/comparison.
#
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import re

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score


# ============================================================
# 2. CONFIGURATION
# ============================================================

INPUT_FILE = "news_classification.csv"

RESULTS_DIR = "results"

OUTPUT_FILE = os.path.join(
    RESULTS_DIR,
    "clustered_articles.csv"
)

# K values that will be tested
K_VALUES = range(2, 11)

# Number of TF-IDF features
MAX_FEATURES = 5000

# Random state makes results reproducible
RANDOM_STATE = 42


# ============================================================
# 3. CREATE RESULTS DIRECTORY
# ============================================================

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 4. LOAD DATASET
# ============================================================

print("=" * 60)
print("STEP 1 - LOADING DATASET")
print("=" * 60)

df = pd.read_csv(INPUT_FILE)

print(f"Dataset shape: {df.shape}")
print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# 5. BASIC DATA INSPECTION
# ============================================================

print("\n" + "=" * 60)
print("STEP 2 - DATA INSPECTION")
print("=" * 60)

print("\nMissing values:")
print(df.isnull().sum())

print("\nNumber of duplicate rows:")
print(df.duplicated().sum())


# ============================================================
# 6. CHECK REQUIRED COLUMN
# ============================================================

if "Title" not in df.columns:
    raise ValueError(
        "The dataset must contain a column named 'title'."
    )


# ============================================================
# 7. REMOVE ROWS WITH MISSING TITLES
# ============================================================

df = df.dropna(subset=["Title"]).copy()

print(f"\nRows after removing missing titles: {len(df)}")


# ============================================================
# 8. REMOVE DUPLICATE TITLES
# ============================================================

before_duplicates = len(df)

df = df.drop_duplicates(
    subset=["Title"]
).copy()

after_duplicates = len(df)

print(
    f"Duplicate titles removed: "
    f"{before_duplicates - after_duplicates}"
)

print(f"Articles remaining: {len(df)}")


# ============================================================
# 9. TEXT CLEANING
# ============================================================

print("\n" + "=" * 60)
print("STEP 3 - CLEANING ARTICLE TITLES")
print("=" * 60)


def clean_text(text):
    """
    Clean an article title.

    Operations:
    1. Convert text to lowercase
    2. Remove punctuation and numbers
    3. Remove extra whitespace
    """

    text = str(text).lower()

    # Keep alphabetic characters and spaces
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


df["clean_title"] = df["Title"].apply(clean_text)

print("\nExample of cleaned titles:")

for i in range(min(5, len(df))):
    print(f"\nOriginal: {df.iloc[i]['Title']}")
    print(f"Cleaned:  {df.iloc[i]['clean_title']}")


# ============================================================
# 10. REMOVE EMPTY TITLES AFTER CLEANING
# ============================================================

df = df[df["clean_title"].str.strip() != ""].copy()

print(
    f"\nArticles after removing empty titles: "
    f"{len(df)}"
)


# ============================================================
# 11. TF-IDF VECTORIZATION
# ============================================================

print("\n" + "=" * 60)
print("STEP 4 - TF-IDF VECTORIZATION")
print("=" * 60)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=MAX_FEATURES,
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(df["clean_title"])

print(f"TF-IDF matrix shape: {X.shape}")
print(
    f"Number of TF-IDF features: "
    f"{len(vectorizer.get_feature_names_out())}"
)


# ============================================================
# 12. REDUCE DIMENSIONS FOR CLUSTERING
# ============================================================
#
# TF-IDF can contain thousands of dimensions.
# TruncatedSVD reduces the dimensionality while
# keeping important information.
#
# We use 50 dimensions for clustering.
# ============================================================

print("\n" + "=" * 60)
print("STEP 5 - DIMENSIONALITY REDUCTION")
print("=" * 60)

n_components = min(50, X.shape[1] - 1)

svd = TruncatedSVD(
    n_components=n_components,
    random_state=RANDOM_STATE
)

X_reduced = svd.fit_transform(X)

print(f"Reduced matrix shape: {X_reduced.shape}")

explained_variance = svd.explained_variance_ratio_.sum()

print(
    f"Approximate variance retained: "
    f"{explained_variance:.2%}"
)


# ============================================================
# 13. TEST DIFFERENT K VALUES
# ============================================================

print("\n" + "=" * 60)
print("STEP 6 - TESTING DIFFERENT K VALUES")
print("=" * 60)

inertia_values = []
silhouette_values = []

for k in K_VALUES:

    print(f"\nTesting K = {k}")

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=10
    )

    cluster_labels = model.fit_predict(X_reduced)

    inertia = model.inertia_

    silhouette = silhouette_score(
        X_reduced,
        cluster_labels
    )

    inertia_values.append(inertia)
    silhouette_values.append(silhouette)

    print(f"Inertia: {inertia:.2f}")
    print(f"Silhouette Score: {silhouette:.4f}")


# ============================================================
# 14. SAVE EVALUATION RESULTS
# ============================================================

evaluation_results = pd.DataFrame({
    "k": list(K_VALUES),
    "inertia": inertia_values,
    "silhouette_score": silhouette_values
})

evaluation_results.to_csv(
    os.path.join(
        RESULTS_DIR,
        "k_evaluation_results.csv"
    ),
    index=False
)


# ============================================================
# 15. ELBOW GRAPH
# ============================================================

print("\n" + "=" * 60)
print("STEP 7 - CREATING ELBOW GRAPH")
print("=" * 60)

plt.figure(figsize=(8, 5))

plt.plot(
    list(K_VALUES),
    inertia_values,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Selecting K")

plt.xticks(list(K_VALUES))
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "elbow_method.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 16. SILHOUETTE SCORE GRAPH
# ============================================================

print("\n" + "=" * 60)
print("STEP 8 - CREATING SILHOUETTE GRAPH")
print("=" * 60)

plt.figure(figsize=(8, 5))

plt.plot(
    list(K_VALUES),
    silhouette_values,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score for Different K Values")

plt.xticks(list(K_VALUES))
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "silhouette_scores.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 17. SELECT FINAL K
# ============================================================
#
# We initially select the K with the highest
# silhouette score.
#
# The elbow graph should also be inspected before
# making the final decision.
# ============================================================

best_index = silhouette_values.index(
    max(silhouette_values)
)

best_k = list(K_VALUES)[best_index]

print("\n" + "=" * 60)
print("STEP 9 - SELECTING FINAL K")
print("=" * 60)

print(f"Best K according to silhouette score: {best_k}")

print(
    f"Silhouette Score: "
    f"{silhouette_values[best_index]:.4f}"
)


# ============================================================
# 18. TRAIN FINAL K-MEANS MODEL
# ============================================================

print("\n" + "=" * 60)
print("STEP 10 - TRAINING FINAL K-MEANS MODEL")
print("=" * 60)

final_model = KMeans(
    n_clusters=best_k,
    random_state=RANDOM_STATE,
    n_init=10
)

final_clusters = final_model.fit_predict(X_reduced)

df["cluster"] = final_clusters

print("Final clustering completed.")


# ============================================================
# 19. DISPLAY CLUSTER SIZES
# ============================================================

print("\n" + "=" * 60)
print("STEP 11 - CLUSTER DISTRIBUTION")
print("=" * 60)

cluster_counts = (
    df["cluster"]
    .value_counts()
    .sort_index()
)

print(cluster_counts)


# ============================================================
# 20. CLUSTER DISTRIBUTION GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

cluster_counts.plot(
    kind="bar"
)

plt.xlabel("Cluster")
plt.ylabel("Number of Articles")
plt.title("Number of Articles in Each Cluster")

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "cluster_distribution.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 21. 2D VISUALIZATION
# ============================================================
#
# We reduce the TF-IDF data to TWO dimensions only
# for visualization.
#
# This is separate from the 50-dimensional representation
# used for clustering.
# ============================================================

print("\n" + "=" * 60)
print("STEP 12 - CREATING 2D CLUSTER VISUALIZATION")
print("=" * 60)

svd_2d = TruncatedSVD(
    n_components=2,
    random_state=RANDOM_STATE
)

X_2d = svd_2d.fit_transform(X)


# ============================================================
# 22. CREATE SCATTER PLOT
# ============================================================

plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X_2d[:, 0],
    X_2d[:, 1],
    c=final_clusters,
    cmap="tab10",
    alpha=0.7,
    s=15
)

plt.xlabel("Component 1")
plt.ylabel("Component 2")

plt.title(
    f"K-Means Clustering of Article Titles "
    f"(K = {best_k})"
)

plt.colorbar(
    scatter,
    label="Cluster"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "cluster_visualization.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 23. ANALYZE ORIGINAL CATEGORIES
# ============================================================
#
# IMPORTANT:
# The category column was NOT used during clustering.
#
# We only use it now to understand what the discovered
# clusters contain.
# ============================================================

if "category" in df.columns:

    print("\n" + "=" * 60)
    print("STEP 13 - CLUSTER VS ORIGINAL CATEGORY")
    print("=" * 60)

    category_comparison = pd.crosstab(
        df["cluster"],
        df["category"]
    )

    print(category_comparison)

    category_comparison.to_csv(
        os.path.join(
            RESULTS_DIR,
            "cluster_category_comparison.csv"
        )
    )


# ============================================================
# 24. DISPLAY SAMPLE ARTICLES FROM EACH CLUSTER
# ============================================================

print("\n" + "=" * 60)
print("STEP 14 - SAMPLE ARTICLES FROM EACH CLUSTER")
print("=" * 60)

for cluster_number in sorted(
    df["cluster"].unique()
):

    print("\n" + "-" * 60)
    print(f"CLUSTER {cluster_number}")
    print("-" * 60)

    cluster_articles = df[
        df["cluster"] == cluster_number
    ]["title"].head(10)

    for title in cluster_articles:
        print(f"- {title}")


# ============================================================
# 25. SAVE FINAL DATASET
# ============================================================

print("\n" + "=" * 60)
print("STEP 15 - SAVING RESULTS")
print("=" * 60)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"Clustered dataset saved to: "
    f"{OUTPUT_FILE}"
)

print("\nGenerated result files:")

print("- clustered_articles.csv")
print("- k_evaluation_results.csv")
print("- elbow_method.png")
print("- silhouette_scores.png")
print("- cluster_distribution.png")
print("- cluster_visualization.png")

if "category" in df.columns:
    print("- cluster_category_comparison.csv")


# ============================================================
# 26. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("CLUSTERING COMPLETE")
print("=" * 60)

print(f"Total articles: {len(df)}")
print(f"Number of clusters: {best_k}")
print(
    f"Final inertia: "
    f"{final_model.inertia_:.2f}"
)

final_silhouette = silhouette_score(
    X_reduced,
    final_clusters
)

print(
    f"Final silhouette score: "
    f"{final_silhouette:.4f}"
)

print("\nAll results have been saved successfully.")

