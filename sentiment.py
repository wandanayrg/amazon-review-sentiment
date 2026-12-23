"""Amazon product review sentiment classifier (positive / negative)."""
import html
import re

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

LABELS = {0: "Negative", 1: "Positive"}


def clean_text(text):
    """Lowercase and strip noise, but keep negations such as 'not'."""
    text = html.unescape(str(text)).lower().replace("\u2019", "'")
    text = re.sub(r"<[^>]+>|https?://\S+|www\.\S+", " ", text)
    text = text.replace("can't", "can not").replace("won't", "will not")
    text = text.replace("n't", " not")
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(text.split())


def load_data(n_per_class=20000, seed=42):
    """Download Amazon Polarity and return a balanced sample."""
    from datasets import load_dataset

    df = load_dataset("fancyzhx/amazon_polarity", split="test").to_pandas()
    df = df.groupby("label").sample(n_per_class, random_state=seed)
    df["review"] = df["title"].fillna("") + " " + df["content"].fillna("")
    return df[["review", "label"]].reset_index(drop=True)


def prepare(df):
    df = df.dropna().copy()
    df["clean"] = df["review"].apply(clean_text)
    df = df[df["clean"] != ""].drop_duplicates("clean")
    return train_test_split(df["clean"], df["label"], test_size=0.2,
                            stratify=df["label"], random_state=42)


def train_and_compare(X_train, X_test, y_train, y_test, min_df=3):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(C=0.5),
    }
    fitted, rows = {}, []
    for name, model in models.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=min_df,
                                      max_features=100000, sublinear_tf=True)),
            ("model", model),
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        fitted[name] = pipe
        rows.append({"model": name,
                     "accuracy": accuracy_score(y_test, pred),
                     "f1": f1_score(y_test, pred)})
    results = pd.DataFrame(rows).sort_values("f1", ascending=False)
    return fitted, results.reset_index(drop=True)


def predict(model, review):
    return LABELS[int(model.predict([clean_text(review)])[0])]


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = prepare(load_data())
    fitted, results = train_and_compare(X_train, X_test, y_train, y_test)
    print(results.to_string(index=False))
    best = fitted[results.loc[0, "model"]]
    print(classification_report(y_test, best.predict(X_test),
                                target_names=list(LABELS.values())))
    joblib.dump(best, "sentiment_model.joblib")
    while True:
        review = input("Type a review (Enter to quit): ").strip()
        if not review:
            break
        print(predict(best, review))
