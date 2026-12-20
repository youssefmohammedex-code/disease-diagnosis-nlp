import pandas as pd

from analyze_results import analyze
from evaluate import evaluate


def test_comparison_ranks_models_and_reports_directional_errors(processed, results_dir):
    truth = [0, 0, 1, 1, 2, 2, 3, 3]
    evaluate("TF-IDF + LogReg", truth, [0, 1, 1, 1, 0, 2, 3, 3])
    evaluate("HMM", truth, [0, 0, 1, 1, 2, 2, 2, 3])
    output = results_dir / "analysis"
    scores = analyze(results_dir, processed, output, limit=5)
    assert list(scores["model"]) == ["HMM", "TF-IDF + LogReg"]
    best = pd.read_csv(output / "best_errors.csv").iloc[0]
    assert (best["true_label"], best["predicted_label"]) == ("Psoriasis", "Migraine")
    assert best["share_of_true_class"] == 0.5
    assert len(pd.read_csv(output / "baseline_errors.csv")) == 2
    assert (output / "model_comparison.png").is_file()
