"""Clean the Symptom2Disease data and create the shared train/test split.

Owner: Member A. Run once:  python src/preprocess.py
"""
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


def clean(text: str) -> str:
    # TODO (Member A): try adding lemmatization and compare the baseline score with and without it
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in STOPWORDS or t in KEEP]
    return " ".join(tokens)


def main():
    if not RAW.exists():
        raise SystemExit(f"Dataset not found at {RAW}. See data/README.md.")

    df = pd.read_csv(RAW)
    df = df[["label", "text"]].dropna().drop_duplicates(subset="text").reset_index(drop=True)
    df["text"] = df["text"].str.strip()
    df["clean_text"] = df["text"].apply(clean)

    names = sorted(df["label"].unique())
    to_id = {n: i for i, n in enumerate(names)}
    df["label"] = df["label"].map(to_id)

    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df["label"], random_state=SEED)

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["text", "clean_text", "label"]
    train[cols].to_csv(OUT / "train.csv", index=False)
    test[cols].to_csv(OUT / "test.csv", index=False)
    (OUT / "labels.json").write_text(json.dumps({i: n for n, i in to_id.items()}, indent=2))

    print(f"{len(df)} rows, {len(names)} classes -> train {len(train)}, test {len(test)}")


if __name__ == "__main__":
    main()
