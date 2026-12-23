import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
import compare_lengths


def test_length_bins_cover_everything_in_order():
    lengths = np.array([3, 5, 5, 8, 9, 10, 14, 15, 20])
    bins, (low, high) = compare_lengths.length_bins(lengths)
    assert set(bins) == set(compare_lengths.BINS)
    assert lengths[bins == "short"].max() <= low < lengths[bins == "medium"].min()
    assert lengths[bins == "medium"].max() <= high < lengths[bins == "long"].min()


def test_summary_measures_growth_of_the_lead():
    # The plain RNN is right on short, right half the time on medium and wrong on long. The GRU is always right.
    bins = np.repeat(compare_lengths.BINS, 4)
    rnn = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    predictions = pd.concat([
        pd.DataFrame({"row": range(12), "variant": variant, "seed": 42, "label": 0, "predicted": predicted})
        for variant, predicted in (("rnn", rnn), ("gru", [0] * 12))])
    accuracy, leads = compare_lengths.summarize(predictions, bins, samples=50)
    scores = accuracy.set_index(["variant", "length"])["accuracy"]
    assert scores["rnn"].to_dict() == {"short": 1.0, "medium": 0.5, "long": 0.0}
    assert (scores["gru"] == 1).all()
    lead = leads.set_index("variant").loc["gru"]
    assert (lead["lead_short"], lead["lead_medium"], lead["lead_long"], lead["growth"]) == (0, 0.5, 1, 1)


def test_same_disease_accuracy_removes_the_disease_mix():
    # Disease 0 is always right and disease 1 always wrong, whatever the length. Disease 2 has no long text.
    labels = [0, 1, 1, 1, 0, 0, 0, 1, 2]
    predictions = pd.DataFrame({"row": range(9), "variant": "rnn", "label": labels, "predicted": 0})
    result = compare_lengths.same_disease_accuracy(predictions, ["short"] * 4 + ["long"] * 4 + ["short"])
    assert result.iloc[0].to_dict() == {"variant": "rnn", "diseases": 2, "short": 0.5, "long": 0.5}


def test_every_training_row_is_predicted_without_the_test_file(processed, tmp_path, monkeypatch):
    (processed / "test.csv").unlink()
    train = pd.read_csv(processed / "train.csv")
    train["clean_text"] = [" ".join(text.split()[:3 + i % 6]) for i, text in enumerate(train["clean_text"])]
    train.to_csv(processed / "train.csv", index=False)
    output = tmp_path / "lengths"
    monkeypatch.setattr(sys, "argv", ["compare_lengths.py", "--data-dir", str(processed), "--output-dir",
                                      str(output), "--folds", "4", "--seeds", "42", "--epochs", "1",
                                      "--threads", "1"])
    compare_lengths.main()
    predictions = pd.read_csv(output / "predictions.csv")
    for _, rows in predictions.groupby("variant"):
        assert sorted(rows["row"]) == list(range(len(train)))
        assert (rows.sort_values("row")["label"].to_numpy() == train["label"].to_numpy()).all()
    assert set(predictions["variant"]) == {"rnn", "lstm_random", "bilstm", "gru"}
    assert (output / "accuracy_by_length.png").is_file()
