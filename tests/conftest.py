"""Shared test fixtures.

The real dataset is git-ignored, so the tests build a small synthetic dataset
that has the same columns as Symptom2Disease.csv.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DISEASES = {
    "Psoriasis": "I have red scaly patches of skin on my elbows that itch and flake",
    "Common Cold": "I keep sneezing, my nose is runny and my throat feels a little sore",
    "Diabetes": "I am always thirsty, I urinate very often and I feel tired all day",
    "Migraine": "I have a throbbing headache on one side and bright light hurts my eyes",
}


@pytest.fixture
def raw_csv(tmp_path):
    """A Symptom2Disease-shaped CSV: 4 diseases x 10 descriptions."""
    rows = []
    for label, base in DISEASES.items():
        for i in range(10):
            rows.append({"label": label, "text": f"{base}, day {i} of feeling this way ({i}!)"})
    df = pd.DataFrame(rows)
    df.index.name = "Unnamed: 0"
    path = tmp_path / "raw" / "Symptom2Disease.csv"
    path.parent.mkdir()
    df.to_csv(path)
    return path


@pytest.fixture
def processed(tmp_path, raw_csv, monkeypatch):
    """Runs preprocess.main() on the synthetic CSV, writing into tmp_path/processed."""
    import preprocess

    out = tmp_path / "processed"
    monkeypatch.setattr(preprocess, "RAW", raw_csv)
    monkeypatch.setattr(preprocess, "OUT", out)
    preprocess.main()
    return out


@pytest.fixture
def results_dir(tmp_path, processed, monkeypatch):
    """Points evaluate.py at temporary results/ and labels.json so tests never touch the repo."""
    import evaluate

    res = tmp_path / "results"
    monkeypatch.setattr(evaluate, "RESULTS", res)
    monkeypatch.setattr(evaluate, "LABELS", processed / "labels.json")
    return res
