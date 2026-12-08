"""RNN models: LSTM, BiLSTM, GRU.

Owner: Member B.   Run: python src/train_rnn.py

Plan (see docs/disease-diagnosis-plan.html):
  1. Build a vocabulary from train.csv["clean_text"] and convert texts to padded index sequences
     (choose max_len from the text-length histogram in the EDA notebook).
  2. Embedding layer: random init first, then pretrained GloVe 100d (glove.6B.100d.txt, git-ignored).
  3. Models: LSTM -> Dense(24); Bidirectional LSTM + dropout; GRU.
  4. Hold out 10-15% of train.csv as validation (stratified, seed 42) for early stopping and tuning.
     Do NOT tune on test.csv.
  5. For each final model: plot train/val loss and accuracy curves into results/,
     then call evaluate("<model name>", y_test, y_pred).
"""
from pathlib import Path

import pandas as pd

from evaluate import evaluate  # noqa: F401  (use for the final test-set score)

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"
SEED = 42


def main():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    # TODO (Member B): tokenizer + padding
    # TODO (Member B): LSTM / BiLSTM / GRU models
    # TODO (Member B): training loop with early stopping, curves, evaluate(...)
    raise NotImplementedError("RNN models not written yet")


if __name__ == "__main__":
    main()
