"""Checks on the repo itself: data must not be committed, and shared files keep their format."""
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def tracked_files():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.splitlines()


def test_no_datasets_or_model_weights_committed():
    banned_ext = (".pt", ".h5", ".keras", ".safetensors", ".bin", ".pkl", ".zip")
    bad = [f for f in tracked_files()
           if f.endswith(banned_ext)
           or (f.startswith(("data/raw/", "data/processed/", "models/")) and not f.endswith(".gitkeep"))]
    assert bad == [], f"These files must not be committed: {bad}"


def test_no_large_files_committed():
    big = [f for f in tracked_files() if (ROOT / f).exists() and (ROOT / f).stat().st_size > 5_000_000]
    assert big == [], f"Files over 5 MB: {big}"


def test_robustness_set_format():
    df = pd.read_csv(ROOT / "tests" / "robustness_set.csv")
    assert list(df.columns) == ["text", "expected_label", "written_by"]
    assert df["text"].isna().sum() == 0
    assert df["expected_label"].isna().sum() == 0
