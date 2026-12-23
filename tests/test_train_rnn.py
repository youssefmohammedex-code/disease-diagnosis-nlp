import argparse
import csv
import statistics
import sys

import pytest

torch = pytest.importorskip("torch")
import train_rnn


@pytest.mark.parametrize("variant", train_rnn.VARIANTS)
def test_classifier_ignores_padded_timesteps(variant):
    model = train_rnn.RecurrentClassifier(variant, 10, 4, 8, 6, 0.2).eval()
    ids = torch.tensor([[2, 0, 0], [2, 3, 4], [0, 0, 0]])
    lengths = torch.tensor([1, 3, 1])
    modified = torch.tensor([[2, 5, 6], [2, 3, 4], [0, 7, 8]])
    with torch.no_grad():
        logits = model(ids, lengths)
        assert logits.shape == (3, 4)
        torch.testing.assert_close(logits, model(modified, lengths))
        for row, length in enumerate(lengths):
            torch.testing.assert_close(logits[row:row + 1], model(ids[row:row + 1, :length], lengths[row:row + 1]))


def test_train_then_score_all_models(results_dir, processed, tmp_path, monkeypatch):
    output = tmp_path / "rnn"
    glove = tmp_path / "glove.txt"
    glove.write_text("sneezing " + " ".join(["0.1"] * 100) + "\n", encoding="utf-8")
    test_path = processed / "test.csv"
    locked_path = test_path.rename(processed / "locked.csv")
    args = ["train_rnn.py", "--data-dir", str(processed), "--output-dir", str(output), "--threads", "1"]
    monkeypatch.setattr(sys, "argv", args + ["--epochs", "1", "--glove", str(glove), "--tune"])
    train_rnn.main()
    assert not results_dir.exists()
    with (output / "runs.csv").open(newline="", encoding="utf-8") as stream:
        runs = list(csv.DictReader(stream))
    assert len(runs) == 24
    assert all(int(run["epochs_run"]) == 1 for run in runs)
    for variant in train_rnn.VARIANTS:
        assert (output / f"curves_{variant}.png").is_file()
        assert (output / f"{variant}.pt").is_file()

    locked_path.rename(test_path)
    monkeypatch.setattr(sys, "argv", args + ["--evaluate-test"])
    train_rnn.main()
    results_csv = results_dir / "results.csv"
    with results_csv.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["model"] for row in rows} == {model[0] for model in train_rnn.VARIANTS.values()}
    assert len(rows) == len(list(results_dir.glob("cm_*.png"))) == 5
    before = results_csv.read_bytes()
    with pytest.raises(SystemExit, match="No unscored"):
        train_rnn.main()
    assert results_csv.read_bytes() == before


def test_seed_runs_are_summarized_without_the_test_file(processed, tmp_path, monkeypatch):
    output = tmp_path / "rnn"
    (processed / "test.csv").unlink()
    monkeypatch.setattr(train_rnn, "VARIANTS", {"gru": train_rnn.VARIANTS["gru"]})
    monkeypatch.setattr(sys, "argv", ["train_rnn.py", "--data-dir", str(processed), "--output-dir", str(output),
                                      "--threads", "1", "--epochs", "3", "--seeds", "42", "43", "44"])
    train_rnn.main()

    def rows(name):
        with (output / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    runs, (selected,), (summary,) = rows("seed_runs.csv"), rows("selected.csv"), rows("seed_summary.csv")
    assert [run["seed"] for run in runs] == ["42", "43", "44"]
    # Seed 42 is the seed of the saved checkpoint, so repeating it must give the same result
    assert runs[0]["val_macro_f1"] == selected["val_macro_f1"]
    assert runs[0]["best_epoch"] == selected["best_epoch"]
    scores = [float(run["val_macro_f1"]) for run in runs]
    assert float(summary["val_macro_f1_mean"]) == pytest.approx(statistics.mean(scores))
    assert float(summary["val_macro_f1_std"]) == pytest.approx(statistics.stdev(scores))


def test_seed_changes_the_trained_weights(processed):
    data = train_rnn.prepare(data_dir=processed, include_test=False)
    args = argparse.Namespace(batch_size=8, epochs=1, patience=1)
    fit = lambda seed: train_rnn.fit("gru", train_rnn.DEFAULT_CONFIG, data, args, "cpu", seed=seed)[0]
    first, again, other = fit(42), fit(42), fit(43)
    assert all(torch.equal(first[name], again[name]) for name in first)
    assert not torch.equal(first["classifier.weight"], other["classifier.weight"])


@pytest.mark.parametrize("extra", [["--seeds", "42"], ["--seeds", "42", "42"], ["--seeds", "-1", "42"],
                                   ["--seeds", "42", "43", "--evaluate-test"]])
def test_invalid_seed_options_are_rejected(extra, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_rnn.py", *extra])
    with pytest.raises(SystemExit) as error:
        train_rnn.main()
    assert error.value.code == 2
