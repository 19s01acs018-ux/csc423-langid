"""
CSC423 NLP Term Project
Language Identification System for Short Text in Swahili and Local Kenyan Languages
Author: [Your Name]
"""

import pandas as pd
import numpy as np
import re
import joblib
import json
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────
def load_data(filepath="dataset.csv"):
    df = pd.read_csv(filepath)
    print(f"[DATA] Loaded {len(df)} samples")
    print(df['language'].value_counts())
    return df


# ─────────────────────────────────────────────
# 2. DATA PREPROCESSING
# ─────────────────────────────────────────────
SHENG_NORMALISE = {
    "base":   "home", "mob":  "many", "poa": "cool", "buda": "friend",
    "maze":   "wow",  "fala": "fool", "vibes": "feelings", "show": "event",
    "stage":  "level","rada": "awake","fire": "great", "jama": "person",
    "dame":   "girl", "pesa": "money","thao": "thousand",
    "mzigo":  "burden","sawa":"okay",
}

def preprocess_text(text: str) -> str:
    """
    Full preprocessing pipeline:
      1. Lowercase
      2. Remove URLs / emails
      3. Remove punctuation (keep letters & spaces)
      4. Normalise repeated spaces
      5. Lightly normalise Sheng slang
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|@\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)          # remove punctuation
    text = re.sub(r"\d+", " ", text)               # remove digits
    text = re.sub(r"\s+", " ", text).strip()       # collapse spaces

    # Sheng normalisation
    tokens = text.split()
    tokens = [SHENG_NORMALISE.get(t, t) for t in tokens]
    return " ".join(tokens)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['clean_text'] = df['text'].apply(preprocess_text)
    return df


# ─────────────────────────────────────────────
# 3. FEATURE EXTRACTION  (char n-grams + word TF-IDF)
# ─────────────────────────────────────────────
def build_vectorizer():
    """Character n-grams (2-4) are highly effective for language ID."""
    return TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=(2, 4),
        max_features=8000,
        sublinear_tf=True
    )


# ─────────────────────────────────────────────
# 4. MODEL DEFINITIONS
# ─────────────────────────────────────────────
def get_models():
    return {
        "Naive Bayes":          MultinomialNB(alpha=0.5),
        "Logistic Regression":  LogisticRegression(max_iter=1000, C=5, solver='lbfgs'),
        "SVM (LinearSVC)":      LinearSVC(C=1.0, max_iter=2000),
        "Decision Tree":        DecisionTreeClassifier(max_depth=30, random_state=42),
    }


# ─────────────────────────────────────────────
# 5. TRAINING & EVALUATION
# ─────────────────────────────────────────────
def evaluate_model(name, model, X_test, y_test, label_names):
    y_pred = model.predict(X_test)
    results = {
        "model":     name,
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, average='macro', zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, average='macro', zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, average='macro', zero_division=0), 4),
        "y_pred":    y_pred,
        "report":    classification_report(y_test, y_pred, zero_division=0)
    }
    return results


def train_and_evaluate(df):
    X = np.array(df['clean_text'].tolist())
    y = np.array(df['language'].tolist())
    label_names = sorted(df['language'].unique())

    # Use stratify only when all classes have >=2 members
    from collections import Counter
    counts = Counter(y)
    can_stratify = all(v >= 2 for v in counts.values())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y if can_stratify else None
    )
    print(f"\n[SPLIT] Train: {len(X_train)}  |  Test: {len(X_test)}")

    vectorizer = build_vectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    all_results = []
    trained_models = {}

    for name, clf in get_models().items():
        clf.fit(X_train_vec, y_train)
        res = evaluate_model(name, clf, X_test_vec, y_test, label_names)
        all_results.append(res)
        trained_models[name] = clf
        print(f"\n── {name} ──")
        print(f"  Accuracy : {res['accuracy']}")
        print(f"  Precision: {res['precision']}")
        print(f"  Recall   : {res['recall']}")
        print(f"  F1-Score : {res['f1']}")
        print(res['report'])

    return vectorizer, trained_models, all_results, label_names, y_test


# ─────────────────────────────────────────────
# 6. PLOTS
# ─────────────────────────────────────────────
def plot_comparison(all_results, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    names    = [r['model'] for r in all_results]
    metrics  = ['accuracy', 'precision', 'recall', 'f1']
    colors   = ['#4CAF50', '#2196F3', '#FF9800', '#E91E63']

    x = np.arange(len(names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (m, c) in enumerate(zip(metrics, colors)):
        vals = [r[m] for r in all_results]
        bars = ax.bar(x + i * width, vals, width, label=m.capitalize(), color=c, alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8)

    ax.set_ylabel('Score')
    ax.set_title('Model Comparison – Language Identification')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(names, rotation=15, ha='right')
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "model_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] Saved {path}")


def plot_confusion_matrix(best_model_result, y_test, label_names, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    cm = confusion_matrix(y_test, best_model_result['y_pred'], labels=label_names)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_names, yticklabels=label_names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f"Confusion Matrix – {best_model_result['model']}")
    fig.tight_layout()
    path = os.path.join(out_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] Saved {path}")


# ─────────────────────────────────────────────
# 7. SAVE BEST MODEL
# ─────────────────────────────────────────────
def save_best_model(vectorizer, trained_models, all_results, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    best = max(all_results, key=lambda r: r['f1'])
    print(f"\n[BEST MODEL] {best['model']}  (F1 = {best['f1']})")

    clf = trained_models[best['model']]
    joblib.dump(vectorizer, os.path.join(out_dir, "vectorizer.pkl"))
    joblib.dump(clf, os.path.join(out_dir, "best_model.pkl"))

    # Save summary JSON for the web app
    summary = [
        {k: v for k, v in r.items() if k != 'y_pred' and k != 'report'}
        for r in all_results
    ]
    with open(os.path.join(out_dir, "results_summary.json"), "w") as f:
        json.dump({"best": best['model'], "results": summary}, f, indent=2)

    print("[SAVE] vectorizer.pkl, best_model.pkl, results_summary.json")
    return best['model']


# ─────────────────────────────────────────────
# 8. INFERENCE
# ─────────────────────────────────────────────
def predict(text: str, vectorizer, model) -> str:
    clean = preprocess_text(text)
    vec   = vectorizer.transform([clean])
    return model.predict(vec)[0]


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data("dataset.csv")
    df = preprocess_dataframe(df)

    vectorizer, trained_models, all_results, label_names, y_test = train_and_evaluate(df)

    plot_comparison(all_results)
    best_result = max(all_results, key=lambda r: r['f1'])
    plot_confusion_matrix(best_result, y_test, label_names)

    best_name = save_best_model(vectorizer, trained_models, all_results)

    # Quick inference demo
    test_inputs = [
        "Habari yako leo",
        "Wacha tuende base",
        "An gi tich matek",
        "Ndiagithia mwega muno",
        "How are you doing",
    ]
    vect = joblib.load("outputs/vectorizer.pkl")
    clf  = joblib.load("outputs/best_model.pkl")

    print("\n── Live Predictions ──")
    for t in test_inputs:
        lang = predict(t, vect, clf)
        print(f"  '{t}'  →  {lang}")
