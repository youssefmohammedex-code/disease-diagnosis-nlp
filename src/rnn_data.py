"""Data pipeline for the recurrent models (RNN / LSTM / BiLSTM / GRU).

Owner: Member B.

Steps:
  1. load_splits():   train.csv -> stratified train/validation split (seed 42), test.csv untouched
  2. Vocab:           word -> id, built from the TRAINING split only (no leakage from val/test)
  3. choose_max_len(): pad/truncate length = 95th percentile of training sentence lengths
  4. pad():           id lists -> fixed-size int64 matrix + true lengths (for pack_padded_sequence)
  5. glove_matrix():  optional pretrained GloVe embedding weights for the vocabulary
  6. make_loaders():  PyTorch DataLoaders (torch is imported only here, so the rest is testable without it)

Quick look at the pipeline:  python src/rnn_data.py
"""
import gzip
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
SEED = 42
VAL_SIZE = 0.15

PAD, UNK = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1


def tokenize(text):
    """clean_text is already lowercased and stripped by preprocess.py, so whitespace split is enough."""
    if not isinstance(text, str):
        return []
    return text.split()


class Vocab:
    def __init__(self, texts, min_freq=1, max_size=None):
        counts = Counter(tok for t in texts for tok in tokenize(t))
        words = sorted((w for w, c in counts.items() if c >= min_freq), key=lambda w: (-counts[w], w))
        if max_size is not None:
            words = words[:max_size]
        self.itos = [PAD, UNK] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text):
        return [self.stoi.get(tok, UNK_ID) for tok in tokenize(text)]


def choose_max_len(texts, percentile=95):
    lengths = [len(tokenize(t)) for t in texts]
    if not lengths:
        return 1
    return max(1, int(np.ceil(np.percentile(lengths, percentile))))


def pad(sequences, max_len):
    """Right-pads with PAD_ID and truncates to max_len.

    Returns (ids [n, max_len] int64, lengths [n] int64). Every length is at least 1,
    because pack_padded_sequence rejects zero-length rows. An empty text becomes a single <pad>.
    """
    ids = np.full((len(sequences), max_len), PAD_ID, dtype=np.int64)
    lengths = np.ones(len(sequences), dtype=np.int64)
    for i, seq in enumerate(sequences):
        seq = seq[:max_len]
        ids[i, :len(seq)] = seq
        lengths[i] = max(len(seq), 1)
    return ids, lengths


def read_split(data_dir, name):
    path = (Path(data_dir) if data_dir else DATA) / name
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Use the team's shared split files, or see data/README.md "
                         "for how to reproduce them with src/preprocess.py.")
    # keep_default_na=False: a fully-cleaned empty sentence stays "" instead of turning into NaN
    return pd.read_csv(path, keep_default_na=False)


def load_splits(val_size=VAL_SIZE, data_dir=None, include_test=True):
    train = read_split(data_dir, "train.csv")
    test = read_split(data_dir, "test.csv") if include_test else None
    train, val = train_test_split(train, test_size=val_size, stratify=train["label"], random_state=SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test


def glove_matrix(vocab, glove_path, dim=100, seed=SEED):
    """Embedding weights [len(vocab), dim]. Words found in GloVe get its vector;
    others get small random vectors; <pad> stays all zeros. Returns (matrix, coverage)."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0, 0.1, (len(vocab), dim)).astype(np.float32)
    matrix[PAD_ID] = 0.0
    found = 0
    opener = gzip.open if Path(glove_path).suffix == ".gz" else open
    with opener(glove_path, "rt", encoding="utf-8") as f:
        for line in f:
            word, *values = line.rstrip().split(" ")
            idx = vocab.stoi.get(word)
            if idx is not None and idx > UNK_ID and len(values) == dim:
                matrix[idx] = np.asarray(values, dtype=np.float32)
                found += 1
    coverage = found / max(len(vocab) - 2, 1)
    return matrix, coverage


def encode_split(df, vocab, max_len):
    ids, lengths = pad([vocab.encode(t) for t in df["clean_text"]], max_len)
    return {"ids": ids, "lengths": lengths, "labels": df["label"].to_numpy(dtype=np.int64)}


def prepare(val_size=VAL_SIZE, max_len=None, min_freq=1, data_dir=None, include_test=True):
    """Encode the shared splits, optionally leaving the locked test file unopened."""
    train, val, test = load_splits(val_size, data_dir, include_test)
    vocab = Vocab(train["clean_text"], min_freq=min_freq)
    max_len = max_len or choose_max_len(train["clean_text"])

    data = {
        "vocab": vocab,
        "max_len": max_len,
        "num_classes": int(max(train["label"].max(), val["label"].max())) + 1,
        "train": encode_split(train, vocab, max_len),
        "val": encode_split(val, vocab, max_len),
    }
    if test is not None:
        data["test"] = encode_split(test, vocab, max_len)
        data["num_classes"] = int(max(data["num_classes"] - 1, test["label"].max())) + 1
    return data


def make_loaders(data, batch_size=32, seed=SEED):
    """Returns {"train", "val", "test"} DataLoaders yielding (ids, lengths, labels) batches."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    def ds(s):
        # torch.tensor copies, so read-only numpy arrays from pandas are safe
        return TensorDataset(torch.tensor(s["ids"]), torch.tensor(s["lengths"]), torch.tensor(s["labels"]))

    g = torch.Generator().manual_seed(seed)
    return {
        name: DataLoader(ds(split), batch_size=batch_size, shuffle=name == "train",
                         generator=g if name == "train" else None)
        for name, split in data.items()
        if name in ("train", "val", "test")
    }


def summary(data):
    oov = (data["val"]["ids"] == UNK_ID).sum() / max((data["val"]["ids"] != PAD_ID).sum(), 1)
    cut = (data["train"]["lengths"] >= data["max_len"]).mean()
    test_count = f" | test {len(data['test']['labels'])}" if "test" in data else ""
    return (f"vocab {len(data['vocab'])} | max_len {data['max_len']} | classes {data['num_classes']}\n"
            f"train {len(data['train']['labels'])} | val {len(data['val']['labels'])}{test_count}\n"
            f"val tokens unknown to vocab: {oov:.1%} | train sentences that fill max_len (maybe cut): {cut:.1%}")


if __name__ == "__main__":
    print(summary(prepare()))
