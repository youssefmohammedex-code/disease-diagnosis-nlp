"""TF-IDF + Logistic Regression baseline (reference score for the neural models).

Owner: Member A.   Run: python src/baseline.py
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

import evaluate as shared
from preprocess import clean, load_lemmatizer
from rnn_data import load_splits, read_split

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"
MODEL_NAME = "TF-IDF + LogReg"


def build_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
        LogisticRegression(max_iter=2000, C=10),
    )


def compare_lemmatization(data_dir, output):
    train, val, _ = load_splits(data_dir=data_dir, include_test=False)
    lemmatizer = load_lemmatizer()
    scores = []
    for name, train_text, val_text in (
        ("frozen_preprocessing", train["clean_text"], val["clean_text"]),
        ("wordnet_lemmas", train["text"].map(lambda text: clean(text, lemmatizer)),
         val["text"].map(lambda text: clean(text, lemmatizer))),
    ):
        model = build_model().fit(train_text, train["label"])
        predicted = model.predict(val_text)
        scores.append({"preprocessing": name, "validation_accuracy": accuracy_score(val["label"], predicted),
                       "validation_macro_f1": f1_score(val["label"], predicted, average="macro",
                                                       zero_division=0)})
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(scores)
    metrics.to_csv(output, index=False)
    print(metrics.to_string(index=False))


def main(data_dir=None, results_dir=None):
    data_dir = DATA if data_dir is None else data_dir
    results_dir = shared.RESULTS if results_dir is None else results_dir
    if shared.already_scored(MODEL_NAME, results_dir):
        raise SystemExit(f"{MODEL_NAME} is already recorded in {results_dir / 'results.csv'}.")
    train = read_split(data_dir, "train.csv")
    test = read_split(data_dir, "test.csv")
    model = build_model().fit(train["clean_text"], train["label"])
    return shared.evaluate(MODEL_NAME, test["label"], model.predict(test["clean_text"]), notes="baseline",
                           labels_path=data_dir / "labels.json", results_dir=results_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--results-dir", type=Path, default=shared.RESULTS)
    parser.add_argument("--compare-lemmatization", action="store_true")
    args = parser.parse_args()
    if args.compare_lemmatization:
        compare_lemmatization(args.data_dir, args.results_dir / "lemmatization_validation.csv")
    else:
        main(args.data_dir, args.results_dir)
