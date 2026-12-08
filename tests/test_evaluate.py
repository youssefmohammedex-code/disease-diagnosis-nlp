import csv

import pytest

import evaluate


def test_perfect_predictions_score_one(results_dir):
    y = [0, 1, 2, 3, 0, 1, 2, 3]
    m = evaluate.evaluate("Perfect", y, y)
    assert m["accuracy"] == 1.0
    assert m["f1"] == 1.0


def test_accuracy_is_computed_correctly(results_dir):
    y_true = [0, 0, 1, 1, 2, 2, 3, 3]
    y_pred = [0, 1, 1, 1, 2, 0, 3, 3]  # 6 of 8 correct
    m = evaluate.evaluate("Partial", y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.75)
    for k in ("precision", "recall", "f1"):
        assert 0.0 <= m[k] <= 1.0


def test_writes_confusion_matrix_image(results_dir):
    evaluate.evaluate("My Model/v2", [0, 1, 2, 3], [0, 1, 2, 3])
    assert (results_dir / "cm_my_model_v2.png").exists()


def test_appends_rows_to_results_csv(results_dir):
    evaluate.evaluate("A", [0, 1, 2, 3], [0, 1, 2, 3], notes="first")
    evaluate.evaluate("B", [0, 1, 2, 3], [0, 1, 2, 2], notes="second")
    with (results_dir / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["model"] for r in rows] == ["A", "B"]
    assert rows[0]["accuracy"] == "1.0000"
    assert rows[1]["accuracy"] == "0.7500"
    assert rows[1]["notes"] == "second"


def test_label_names_come_from_labels_json(results_dir):
    assert evaluate.label_names() == ["Common Cold", "Diabetes", "Migraine", "Psoriasis"]
