"""TF-IDF + Logistic Regression baseline (reference score for the neural models).

Owner: Member A.   Run: python src/baseline.py
"""
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from evaluate import evaluate

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"


def main():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
        LogisticRegression(max_iter=2000, C=10),
    )
    model.fit(train["clean_text"], train["label"])
    evaluate("TF-IDF + LogReg", test["label"], model.predict(test["clean_text"]), notes="baseline")


if __name__ == "__main__":
    main()
