"""Transformer fine-tuning: DistilBERT, then optionally Bio_ClinicalBERT.

Owner: Member C.   Run on Colab/Kaggle GPU: python src/train_transformer.py

Plan (see docs/disease-diagnosis-plan.html):
  1. Use the RAW column train.csv["text"]. BERT has its own tokenizer, so don't feed it clean_text.
  2. Model: AutoModelForSequenceClassification("distilbert-base-uncased", num_labels=24).
     Later try "emilyalsentzer/Bio_ClinicalBERT" and keep the better one.
  3. Hold out 10-15% of train.csv as validation (stratified, seed 42). Use about 3-5 epochs, lr 2e-5 to 5e-5.
  4. Save the best model + tokenizer to models/transformer/ (git-ignored).
  5. Call evaluate("DistilBERT", y_test, y_pred) on test.csv once.
  6. Also report top-3 accuracy on tests/robustness_set.csv.
"""
from pathlib import Path

import pandas as pd

from evaluate import evaluate  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "transformer"
SEED = 42


def main():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    # TODO (Member C): tokenize, Trainer setup, fine-tune, save, evaluate(...)
    raise NotImplementedError("Transformer training not written yet")


if __name__ == "__main__":
    main()
