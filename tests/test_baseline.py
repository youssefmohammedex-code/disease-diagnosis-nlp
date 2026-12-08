import csv

import baseline


def test_baseline_runs_end_to_end(processed, results_dir, monkeypatch):
    monkeypatch.setattr(baseline, "DATA", processed)
    baseline.main()

    with (results_dir / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["model"] == "TF-IDF + LogReg"
    # The synthetic classes are trivially separable, so the baseline should get them all right
    assert float(rows[0]["accuracy"]) == 1.0
