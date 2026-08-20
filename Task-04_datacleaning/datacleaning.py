'''import pandas as pd

# ==========================================
# 1. LOAD ORIGINAL DATA
# ==========================================

df = pd.read_csv("scraped_articles.csv")

print("Original rows:", len(df))


# ==========================================
# 2. REMOVE EXACT DUPLICATE ROWS
# ==========================================

df = df.drop_duplicates()


# ==========================================
# 3. REMOVE DUPLICATE ARTICLES
# ==========================================

df = df.drop_duplicates(subset="link")


# ==========================================
# 4. CLEAN TEXT COLUMNS
# ==========================================

text_columns = [
    "title",
    "description",
    "author",
    "content"
]

for column in text_columns:
    df[column] = df[column].astype("string")

    # Replace multiple spaces/newlines/tabs with one space
    df[column] = df[column].str.replace(
        r"\s+",
        " ",
        regex=True
    )

    # Remove spaces from beginning and end
    df[column] = df[column].str.strip()


# ==========================================
# 5. CLEAN URLs
# ==========================================

df["link"] = df["link"].astype("string")
df["link"] = df["link"].str.strip()

# Remove rows where URL is missing
df = df.dropna(subset=["link"])


# ==========================================
# 6. CLEAN PUBLICATION DATE
# ==========================================

df["published"] = pd.to_datetime(
    df["published"],
    errors="coerce",
    utc=True
)

# Convert date to a consistent readable format
df["published"] = df["published"].dt.strftime(
    "%Y-%m-%dT%H:%M:%SZ"
)


# ==========================================
# 7. REMOVE ARTICLES WITHOUT CONTENT
# ==========================================

# Remove missing content
df = df.dropna(subset=["content"])

# Remove empty content
df = df[df["content"].str.strip() != ""]


# ==========================================
# 8. CHECK ARTICLE LENGTH
# ==========================================

df["word_count"] = (
    df["content"]
    .str.split()
    .str.len()
)

print("\nArticles with less than 100 words:")
print(
    df[df["word_count"] < 100][
        ["article_number", "title", "word_count", "link"]
    ]
)


# ==========================================
# 9. REMOVE WORD COUNT FROM FINAL DATASET
# ==========================================

df = df.drop(columns=["word_count"])


# ==========================================
# 10. FINAL CHECK
# ==========================================

print("\n========== FINAL DATA ==========")

print("Rows:", len(df))

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate URLs:")
print(df["link"].duplicated().sum())


# ==========================================
# 11. SAVE AS A NEW FILE
# ==========================================

df.to_csv(
    "cleaned_scraped_data.csv",
    index=False
)

print("\nCleaned data saved as:")
print("cleaned_scraped_data.csv")'''


'''import pandas as pd

# Load the existing cleaned file
df = pd.read_csv("cleaned_scraped_data.csv")

# Article numbers that are manually identified as garbage
garbage_articles = [
    21,
    330,
    10439,
    10492,
    10493
]

# Remove those articles
df = df[~df["article_number"].isin(garbage_articles)]

# Save the changes back into the SAME file
df.to_csv("cleaned_scraped_data.csv", index=False)

print("Removed articles:", garbage_articles)
print("Remaining rows:", len(df))
print("File updated successfully.")'''


'''import pandas as pd

df = pd.read_csv("cleaned_scraped_data.csv")

# Show the last 300 characters of 20 articles
for i, content in enumerate(df["content"].dropna().sample(20), 1):
    print(f"\n========== ARTICLE {i} ==========")
    print(content[-300:])'''




'''import pandas as pd

# Load the current cleaned file
df = pd.read_csv("cleaned_scraped_data.csv")

# Phrases that indicate the actual article has ended
garbage_markers = [
    "Follow BBC",
    "Do you have a story suggestion",
    "Send your story ideas",
    "Listen to the best of BBC",
    "More stories from",
    "News from the Highlands and Islands on BBC Sounds",
    "Your Voice",
]

# Remove everything after the first garbage marker
for marker in garbage_markers:
    df["content"] = df["content"].str.split(
        marker,
        n=1
    ).str[0]

# Clean any extra whitespace left behind
df["content"] = df["content"].str.replace(
    r"\s+",
    " ",
    regex=True
)

df["content"] = df["content"].str.strip()

# Save back into the SAME file
df.to_csv(
    "cleaned_scraped_data.csv",
    index=False
)

print("Content cleaned successfully.")'''


'''import pandas as pd

# Load current cleaned dataset
df = pd.read_csv("cleaned_scraped_data.csv")

# Phrases that clearly indicate BBC promotional/page material
garbage_markers = [
    "Tell us which stories we should cover in",
    "Listen to BBC Radio",
    "Follow BBC",
    "Send your story ideas to",
    "More stories from",
    "News from the Highlands and Islands on BBC Sounds",
    "Your Voice",
    "If you have been affected by any of the issues mentioned in this article please visit BBC Action Line"
]

# Cut content at the first occurrence of any marker
for marker in garbage_markers:
    df["content"] = df["content"].str.split(
        marker,
        n=1
    ).str[0]

# Clean whitespace left after cutting
df["content"] = df["content"].str.replace(
    r"\s+",
    " ",
    regex=True
)

df["content"] = df["content"].str.strip()

# Overwrite the SAME file
df.to_csv("cleaned_scraped_data.csv", index=False)

print("Obvious promotional content removed.")'''



import pandas as pd

# Load the current cleaned file
df = pd.read_csv("cleaned_scraped_data.csv")

'''# Markers that indicate BBC promotional / related-content sections
garbage_markers = [
    "Find out how to join in with Weather Watchers",
    "Or send your photos to Look North",
    "Listen to highlights from",
    "Listen to BBC Radio",
    "Follow BBC",
    "Tell us which stories we should cover",
    "Send your story ideas to",
    "More stories from",
    "News from the",
    "If you submit an image, you do so in accordance with the BBC's terms and conditions",
    "If you have been affected by any of the issues mentioned in this article",
    "BBC national political correspondent",
    "This video can not be played",
    "Listen:",
]

# Cut the content at the FIRST garbage marker found
def clean_content(text):
    if pd.isna(text):
        return text

    for marker in garbage_markers:
        position = text.lower().find(marker.lower())

        if position != -1:
            text = text[:position]

    return text.strip()


# Apply the cleaning function
df["content"] = df["content"].apply(clean_content)

# Clean leftover whitespace
df["content"] = df["content"].str.replace(
    r"\s+",
    " ",
    regex=True
)

df["content"] = df["content"].str.strip()

# Save back into the SAME file
df.to_csv("cleaned_scraped_data.csv", index=False)

print("Content cleaned successfully.")'''



'''remaining = df[
    df["content"].str.contains(
        "Listen to highlights|Weather Watchers|Tell us which stories|Follow BBC|Send your story ideas",
        case=False,
        na=False
    )
]

print("Articles still containing known promotional text:", len(remaining))









import pandas as pd

df = pd.read_csv("cleaned_scraped_data.csv")

patterns = [
    "Listen to highlights",
    "Weather Watchers",
    "Tell us which stories",
    "Follow BBC",
    "Send your story ideas"
]

mask = df["content"].str.contains(
    "|".join(patterns),
    case=False,
    na=False
)

remaining = df[mask]

print("Articles still containing known promotional text:", len(remaining))

for _, row in remaining.iterrows():
    print("\n" + "=" * 80)
    print("ARTICLE NUMBER:", row["article_number"])
    print("TITLE:", row["title"])
    print("ENDING:")
    print(row["content"][-1000:])'''



import pandas as pd

# Load the current cleaned dataset
df = pd.read_csv("cleaned_scraped_data.csv")


# These indicate the START of obvious BBC page/boilerplate material.
# Everything after the marker will be removed.
garbage_markers = [
    "Find out how to join in with BBC Weather Watchers here",
    "Find out how to join in with Weather Watchers here",
    "Follow for more pictures on Instagram from BBC",
    "Archive Pictures can be found on Instagram",
    "Terms and conditions",
    "If you submit a picture, you do so in accordance with the BBC's Terms and Conditions",
    "If you submit an image, you do so in accordance with the BBC's terms and conditions",
    "Your telephone number so we can get back to you if we have any further questions",
    "Please note that while we welcome all your pictures",
    "Tell us which stories we should cover",
    "Listen to highlights from",
    "Listen to BBC Radio",
    "Follow BBC",
    "Send your story ideas to",
    "More stories from",
    "If you have been affected by any of the issues mentioned in this article"
]


def clean_content(text):
    if pd.isna(text):
        return text

    text_lower = text.lower()

    # Find the earliest garbage marker in the article
    positions = []

    for marker in garbage_markers:
        position = text_lower.find(marker.lower())

        if position != -1:
            positions.append(position)

    # If a garbage section was found,
    # keep everything before the FIRST one
    if positions:
        text = text[:min(positions)]

    return text.strip()


# Clean the content column
df["content"] = df["content"].apply(clean_content)


# Remove excessive whitespace
df["content"] = df["content"].str.replace(
    r"\s+",
    " ",
    regex=True
)

df["content"] = df["content"].str.strip()


# Overwrite the SAME file
df.to_csv(
    "cleaned_scraped_data.csv",
    index=False
)

print("Content cleaning completed.")

