import pandas as pd
import joblib

from scipy.sparse import load_npz

from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    f1_score
)


# ============================================================
# SETTINGS
# ============================================================

TRAIN_FILE = "train_data.csv"
TEST_FILE = "test_data.csv"

TRAIN_TFIDF_FILE = "tfidf_train.npz"
TEST_TFIDF_FILE = "tfidf_test.npz"

MODEL_FILE = "svm_model.pkl"
PREDICTIONS_FILE = "svm_predictions.csv"


# ============================================================
# 1. LOAD TRAINING AND TEST DATA
# ============================================================

train_data = pd.read_csv(TRAIN_FILE)
test_data = pd.read_csv(TEST_FILE)


print("=" * 60)
print("DATA LOADED")
print("=" * 60)

print("Training articles:", len(train_data))
print("Testing articles:", len(test_data))


# ============================================================
# 2. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = ["Title", "Category"]

for column in required_columns:

    if column not in train_data.columns:
        raise ValueError(
            f"Column '{column}' was not found in train_data.csv."
        )

    if column not in test_data.columns:
        raise ValueError(
            f"Column '{column}' was not found in test_data.csv."
        )


# ============================================================
# 3. LOAD TF-IDF MATRICES
# ============================================================

X_train = load_npz(TRAIN_TFIDF_FILE)

X_test = load_npz(TEST_TFIDF_FILE)


print("\n" + "=" * 60)
print("TF-IDF FEATURES LOADED")
print("=" * 60)

print("Training TF-IDF shape:", X_train.shape)
print("Testing TF-IDF shape:", X_test.shape)


# ============================================================
# 4. GET LABELS
# ============================================================

y_train = train_data["Category"]

y_test = test_data["Category"]


# ============================================================
# 5. SAFETY CHECK
# ============================================================

if X_train.shape[0] != len(y_train):

    raise ValueError(
        "ERROR: Number of training TF-IDF rows does not "
        "match the number of training labels."
    )


if X_test.shape[0] != len(y_test):

    raise ValueError(
        "ERROR: Number of testing TF-IDF rows does not "
        "match the number of testing labels."
    )


print("\nSafety checks passed.")


# ============================================================
# 6. SHOW CATEGORY DISTRIBUTION
# ============================================================

print("\n" + "=" * 60)
print("TRAINING CATEGORY DISTRIBUTION")
print("=" * 60)

print(y_train.value_counts())


# ============================================================
# 7. CREATE SVM MODEL
# ============================================================

model = LinearSVC(

    # Helps handle class imbalance
    class_weight="balanced",

    # Maximum iterations
    max_iter=10000,

    # Reproducibility
    random_state=42
)


# ============================================================
# 8. TRAIN THE SVM
# ============================================================

print("\n" + "=" * 60)
print("TRAINING LINEAR SVM")
print("=" * 60)


model.fit(
    X_train,
    y_train
)


print("SVM training completed successfully!")


# ============================================================
# 9. MAKE PREDICTIONS
# ============================================================

y_pred = model.predict(
    X_test
)


# ============================================================
# 10. CALCULATE ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)


balanced_accuracy = balanced_accuracy_score(
    y_test,
    y_pred
)


macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)


weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)


# ============================================================
# 11. DISPLAY MODEL PERFORMANCE
# ============================================================

print("\n" + "=" * 60)
print("SVM MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy: {accuracy:.4f}")
print(f"Accuracy (%): {accuracy * 100:.2f}%")

print(f"\nBalanced Accuracy: {balanced_accuracy:.4f}")

print(f"Macro F1 Score: {macro_f1:.4f}")

print(f"Weighted F1 Score: {weighted_f1:.4f}")


# ============================================================
# 12. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ============================================================
# 13. CONFUSION MATRIX
# ============================================================

labels = model.classes_


cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)


print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)


print("\nCategories:")

for i, label in enumerate(labels):

    print(f"{i}: {label}")


print("\nMatrix:")

print(cm)


# ============================================================
# 14. SAVE PREDICTIONS
# ============================================================

predictions = test_data[
    ["Title", "Category"]
].copy()


predictions["Predicted_Category"] = y_pred


predictions["Correct"] = (
    predictions["Category"] ==
    predictions["Predicted_Category"]
)


predictions.to_csv(
    PREDICTIONS_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 15. SAVE TRAINED MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_FILE
)


# ============================================================
# 16. SHOW SAMPLE PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("SAMPLE PREDICTIONS")
print("=" * 60)


number_of_examples = min(
    10,
    len(test_data)
)


for i in range(number_of_examples):

    print("\n" + "-" * 60)

    print("Title:")
    print(test_data["Title"].iloc[i])

    print("\nActual Category:")
    print(y_test.iloc[i])

    print("\nPredicted Category:")
    print(y_pred[i])

    if y_test.iloc[i] == y_pred[i]:

        print("\nCorrect: YES")

    else:

        print("\nCorrect: NO")


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("SVM STAGE COMPLETE")
print("=" * 60)


print("\nFiles created:")

print(MODEL_FILE)

print(PREDICTIONS_FILE)


print("\nPROGRAM FINISHED SUCCESSFULLY!")