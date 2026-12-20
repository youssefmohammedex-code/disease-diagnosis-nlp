import csv

import numpy as np
import pytest

from train_hmm import observation, score_checkpoint, train_checkpoint
from rnn_data import UNK_ID, Vocab


def test_observation_handles_unknown_words_and_empty_text():
    vocab = Vocab(["rash fever"])
    np.testing.assert_array_equal(observation("rash unknown", vocab),
                                  [[vocab.stoi["rash"]], [UNK_ID]])
    np.testing.assert_array_equal(observation("", vocab), [[UNK_ID]])


def test_train_hmm_with_locked_test_then_evaluate_once(processed, results_dir, tmp_path):
    test = processed / "test.csv"
    locked = test.rename(processed / "locked.csv")
    checkpoint = tmp_path / "hmm" / "checkpoint.json"
    fitted = train_checkpoint(processed, checkpoint, candidates=[2, 3], iterations=3)
    assert len(fitted["validation_trials"]) == 2
    assert len(fitted["parameters"]) == 4
    assert "unknown" not in fitted["tokens"]
    assert not results_dir.exists()
    locked.rename(test)

    metrics = score_checkpoint(processed, checkpoint, results_dir)
    assert metrics["accuracy"] >= 0.75
    assert (results_dir / "cm_hmm.png").is_file()
    assert (results_dir / "cm_hmm.csv").is_file()
    assert (results_dir / "report_hmm.csv").is_file()
    with pytest.raises(SystemExit, match="already recorded"):
        score_checkpoint(processed, checkpoint, results_dir)
    with (results_dir / "results.csv").open(newline="", encoding="utf-8") as stream:
        assert [row["model"] for row in csv.DictReader(stream)] == ["HMM"]
