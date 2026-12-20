import json

import pandas as pd
import pytest

import preprocess


def test_clean_lowercases_and_strips_punctuation_and_digits():
    out = preprocess.clean("My HEAD hurts!!! Since 3 days, really?")
    assert out == out.lower()
    assert not any(ch.isdigit() for ch in out)
    assert all(ch.isalpha() or ch == " " for ch in out)
    assert "head" in out and "hurts" in out


def test_clean_keeps_negations():
    # "no"/"not" change the meaning of a symptom, so they must survive stopword removal
    out = preprocess.clean("I do not have a fever and no cough").split()
    assert "not" in out
    assert "no" in out


def test_clean_handles_empty_text():
    assert preprocess.clean("") == ""
    assert preprocess.clean("!!! 123") == ""


def test_split_files_are_created(processed):
    for name in ("train.csv", "test.csv", "labels.json"):
        assert (processed / name).exists(), name


def test_split_has_expected_columns_and_sizes(processed):
    train = pd.read_csv(processed / "train.csv")
    test = pd.read_csv(processed / "test.csv")
    for df in (train, test):
        assert list(df.columns) == ["text", "clean_text", "label"]
    assert len(train) + len(test) == 40
    assert len(test) == pytest.approx(40 * preprocess.TEST_SIZE, abs=1)


def test_split_is_stratified(processed):
    train = pd.read_csv(processed / "train.csv")
    test = pd.read_csv(processed / "test.csv")
    # 10 per class, 20% test -> every class has 8 train / 2 test
    assert set(train["label"].value_counts()) == {8}
    assert set(test["label"].value_counts()) == {2}


def test_no_overlap_between_train_and_test(processed):
    train = pd.read_csv(processed / "train.csv")
    test = pd.read_csv(processed / "test.csv")
    assert set(train["text"]).isdisjoint(set(test["text"]))


def test_labels_json_maps_every_id(processed):
    labels = json.loads((processed / "labels.json").read_text())
    train = pd.read_csv(processed / "train.csv")
    assert sorted(labels.values()) == ["Common Cold", "Diabetes", "Migraine", "Psoriasis"]
    assert set(train["label"].astype(str)) <= set(labels.keys())


def test_split_is_deterministic(processed, tmp_path, raw_csv, monkeypatch):
    first = pd.read_csv(processed / "test.csv")
    out2 = tmp_path / "processed2"
    monkeypatch.setattr(preprocess, "OUT", out2)
    preprocess.main()
    second = pd.read_csv(out2 / "test.csv")
    pd.testing.assert_frame_equal(first, second)


def test_missing_dataset_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(preprocess, "RAW", tmp_path / "nope.csv")
    with pytest.raises(SystemExit, match="data/README.md"):
        preprocess.main()


def test_raw_dataset_audit_trims_before_deduplication(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text("label,text\nA,cough\nA, cough \nB,cough\nB,   \n,headache\n", encoding="utf-8")
    rows, quality = preprocess.read_dataset(path)
    assert rows.to_dict("records") == [{"label": "A", "text": "cough"}]
    assert quality == {"raw_rows": 5, "empty_rows": 2, "duplicate_rows": 2,
                       "unique_rows": 1, "conflicting_duplicate_texts": 1}
