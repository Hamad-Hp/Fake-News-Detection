
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

# ===================================
# 1. LOAD DATASETS
# ===================================

print("Loading datasets...")

real = pd.read_csv("True.csv")
fake = pd.read_csv("Fake.csv")

real["label"] = "REAL"
fake["label"] = "FAKE"

df = pd.concat([real, fake], ignore_index=True)

# ===================================
# 2. PREPROCESS DATA
# ===================================

title = (
    df["title"].fillna("").astype(str)
    if "title" in df else pd.Series("", index=df.index)
)

article = (
    df["text"].fillna("").astype(str)
    if "text" in df else pd.Series("", index=df.index)
)

df["content"] = (title + " " + article).str.strip()

df = df[df["content"].str.len() >= 20]
df = df.drop_duplicates(subset=["content"])

X = df["content"]
y = df["label"]

print("\nDataset distribution:")
print(y.value_counts())

# ===================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ===================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# ===================================
# 4. MACHINE LEARNING ALGORITHMS
# ===================================

algorithms = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Naive Bayes": MultinomialNB(),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=40,
        random_state=42,
        n_jobs=-1
    )
}

models = {}
results = []

# ===================================
# 5. TRAIN MODELS
# ===================================

for name, classifier in algorithms.items():

    print("\nTraining:", name)

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                max_features=20000,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    val_predictions = model.predict(X_val)

    score = f1_score(
        y_val,
        val_predictions,
        average="macro"
    )

    models[name] = model

    results.append({
        "Algorithm": name,
        "Validation_Macro_F1": score
    })

    print("Validation Macro F1:", round(score, 4))

# ===================================
# 6. SELECT BEST MODEL
# ===================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Validation_Macro_F1",
    ascending=False
)

print("\nAlgorithm Comparison:")
print(results_df.to_string(index=False))

best_name = results_df.iloc[0]["Algorithm"]
best_model = models[best_name]

print("\nSelected Model:", best_name)

# ===================================
# 7. TEST BEST MODEL
# ===================================

test_predictions = best_model.predict(X_test)

accuracy = accuracy_score(y_test, test_predictions)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

# ===================================
# 8. CONFUSION MATRIX
# ===================================

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=["FAKE", "REAL"]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["FAKE", "REAL"],
    yticklabels=["FAKE", "REAL"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Fake News Detection")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

# ===================================
# 9. SAVE MODEL
# ===================================

joblib.dump(
    best_model,
    "fake_news_model.pkl"
)

print("\nModel saved successfully!")
print("Best algorithm:", best_name)
print("Project training completed!")
