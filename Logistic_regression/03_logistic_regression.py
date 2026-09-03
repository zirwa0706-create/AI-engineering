import pandas as pd
import joblib

from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression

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

MODEL_FILE = "logistic_regression_model.pkl"
PREDICTIONS_FILE = "predictions.csv"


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
# 2. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = ["Title", "Category"]

for column in required_columns:

    if column not in train_data.columns:
        raise ValueError(
            f"'{column}' not found in train_data.csv."
        )

    if column not in test_data.columns:
        raise ValueError(
            f"'{column}' not found in test_data.csv."
        )


# ============================================================
# 3. LOAD TF-IDF MATRICES
# ============================================================

X_train = load_npz(
    TRAIN_TFIDF_FILE
)

X_test = load_npz(
    TEST_TFIDF_FILE
)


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
        "Training TF-IDF rows do not match "
        "the number of training labels."
    )


if X_test.shape[0] != len(y_test):

    raise ValueError(
        "Testing TF-IDF rows do not match "
        "the number of testing labels."
    )


print("\n" + "=" * 60)
print("TF-IDF DATA LOADED")
print("=" * 60)

print("Training matrix:", X_train.shape)
print("Testing matrix:", X_test.shape)


# ============================================================
# 6. SHOW CLASS DISTRIBUTION
# ============================================================

print("\nTRAINING CATEGORY DISTRIBUTION:")
print(y_train.value_counts())


# ============================================================
# 7. CREATE LOGISTIC REGRESSION MODEL
# ============================================================

model = LogisticRegression(

    # Important for your imbalanced dataset
    class_weight="balanced",

    # Allow enough iterations for convergence
    max_iter=3000,

    random_state=42
)


# ============================================================
# 8. TRAIN MODEL
# ============================================================

print("\n" + "=" * 60)
print("TRAINING LOGISTIC REGRESSION")
print("=" * 60)


model.fit(
    X_train,
    y_train
)


print("Training completed successfully!")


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


# ============================================================
# 11. BALANCED ACCURACY
# ============================================================

balanced_accuracy = balanced_accuracy_score(
    y_test,
    y_pred
)


# ============================================================
# 12. MACRO F1 SCORE
# ============================================================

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
# 13. DISPLAY PERFORMANCE
# ============================================================

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy:          {accuracy:.4f}")
print(f"Accuracy (%):      {accuracy * 100:.2f}%")

print(f"\nBalanced Accuracy: {balanced_accuracy:.4f}")

print(f"Macro F1 Score:    {macro_f1:.4f}")

print(f"Weighted F1 Score: {weighted_f1:.4f}")


# ============================================================
# 14. CLASSIFICATION REPORT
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
# 15. CONFUSION MATRIX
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
# 16. SAVE PREDICTIONS
# ============================================================

predictions = test_data[
    ["Title", "Category"]
].copy()


predictions["Predicted_Category"] = y_pred


# Add Correct / Incorrect column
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
# 17. SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_FILE
)


# ============================================================
# 18. SHOW SAMPLE PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("SAMPLE PREDICTIONS")
print("=" * 60)


number_of_examples = min(10, len(test_data))

for i in range(number_of_examples):

    print("\n" + "-" * 60)

    print("Title:")
    print(test_data["Title"].iloc[i])

    print("\nActual Category:")
    print(y_test.iloc[i])

    print("\nPredicted Category:")
    print(y_pred[i])

    print(
        "\nCorrect:",
        "YES" if y_test.iloc[i] == y_pred[i] else "NO"
    )


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION STAGE COMPLETE")
print("=" * 60)

print("\nFiles created:")

print(MODEL_FILE)
print(PREDICTIONS_FILE)

print("\nPROGRAM FINISHED SUCCESSFULLY!")