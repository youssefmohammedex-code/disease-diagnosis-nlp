"""Clean the Symptom2Disease data and create the shared train/test split.

Owner: Member A. Run once:  python src/preprocess.py
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Symptom2Disease.csv"
OUT = ROOT / "data" / "processed"
SEED = 42
TEST_SIZE = 0.2


def load_stopwords():
    try:
        import nltk
        from nltk.corpus import stopwords
        try:
            return set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            return set(stopwords.words("english"))
    except ImportError:
        return set()


STOPWORDS = load_stopwords()
# Words that matter for symptoms and must not be removed as stopwords
KEEP = {"no", "not", "nor", "very", "too", "few", "more", "most", "against", "off", "up", "down", "after", "before"}


def clean(text: str, lemmatizer=None) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in STOPWORDS or t in KEEP]
    if lemmatizer is not None:
        tokens = [t if t in KEEP else lemmatizer.lemmatize(lemmatizer.lemmatize(t), pos="v") for t in tokens]
    return " ".join(tokens)


def load_lemmatizer():
    from nltk.stem import WordNetLemmatizer

    lemmatizer = WordNetLemmatizer()
    try:
        lemmatizer.lemmatize("words")
    except LookupError:
        raise SystemExit("WordNet is required. Run python -m nltk.downloader wordnet.") from None
    return lemmatizer


def read_dataset(path):
    if not path.is_file():
        raise SystemExit(f"Dataset not found at {path}. See data/README.md.")
    rows = pd.read_csv(path, keep_default_na=False, usecols=["label", "text"], dtype=str)
    rows["label"] = rows["label"].str.strip()
    rows["text"] = rows["text"].str.strip()
    valid = rows[(rows["text"] != "") & (rows["label"] != "")]
    clean_rows = valid.drop_duplicates(subset="text").reset_index(drop=True)
    quality = {"raw_rows": len(rows), "empty_rows": len(rows) - len(valid),
               "duplicate_rows": len(valid) - len(clean_rows), "unique_rows": len(clean_rows),
               "conflicting_duplicate_texts": int((valid.groupby("text")["label"].nunique() > 1).sum())}
    return clean_rows, quality


def main(raw=None, out=None, lemmatize=False):
    out = OUT if out is None else out
    df, quality = read_dataset(RAW if raw is None else raw)
    lemmatizer = load_lemmatizer() if lemmatize else None
    df["clean_text"] = df["text"].map(lambda text: clean(text, lemmatizer))

    names = sorted(df["label"].unique())
    to_id = {n: i for i, n in enumerate(names)}
    df["label"] = df["label"].map(to_id)

    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df["label"], random_state=SEED)

    out.mkdir(parents=True, exist_ok=True)
    cols = ["text", "clean_text", "label"]
    train[cols].to_csv(out / "train.csv", index=False)
    test[cols].to_csv(out / "test.csv", index=False)
    (out / "labels.json").write_text(json.dumps({i: n for n, i in to_id.items()}, indent=2), encoding="utf-8")

    print(f"Dataset checks: {quality}")
    print(f"{len(df)} rows, {len(names)} classes -> train {len(train)}, test {len(test)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--lemmatize", action="store_true", help="write an experimental cleaned split")
    args = parser.parse_args()
    if args.lemmatize and args.output_dir.resolve() == OUT.resolve():
        parser.error("--lemmatize requires a separate --output-dir")
    main(args.raw, args.output_dir, args.lemmatize)
