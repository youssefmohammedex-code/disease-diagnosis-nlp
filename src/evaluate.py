"""Shared evaluation: every model is scored with this so results are comparable.

Owner: Member A.

Usage from any training script:
    from evaluate import evaluate
    evaluate("LSTM", y_true, y_pred)
"""
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LABELS = ROOT / "data" / "processed" / "labels.json"


def label_names(path=None):
    path = LABELS if path is None else Path(path)
    if path.exists():
        m = json.loads(path.read_text(encoding="utf-8"))
        return [m[str(i)] for i in range(len(m))]
    return None


def model_slug(model_name):
    return model_name.lower().replace(" ", "_").replace("/", "_")


def already_scored(model_name, results_dir):
    path = results_dir / "results.csv"
    if not path.is_file():
        return False
    with path.open(newline="", encoding="utf-8") as stream:
        return any(row["model"] == model_name for row in csv.DictReader(stream))


def evaluate(model_name, y_true, y_pred, notes="", labels_path=None, results_dir=None):
    results_dir = RESULTS if results_dir is None else results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    names = label_names(labels_path)
    ids = list(range(len(names))) if names is not None else sorted(set(y_true) | set(y_pred))
    if not (set(y_true) | set(y_pred)) <= set(ids):
        raise ValueError("True and predicted labels must be present in the label map.")
    names = names or [str(label) for label in ids]
    report_args = {"labels": ids, "target_names": names, "zero_division": 0}

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=ids, average="macro",
                                                  zero_division=0)

    print(f"\n=== {model_name} ===")
    print(f"Accuracy {acc:.4f} | Macro P {p:.4f} R {r:.4f} F1 {f1:.4f}\n")
    print(classification_report(y_true, y_pred, **report_args))

    cm = confusion_matrix(y_true, y_pred, labels=ids)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=names or "auto", yticklabels=names or "auto", cbar=False)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion matrix: {model_name} (acc {acc:.3f})")
    plt.tight_layout()
    safe = model_slug(model_name)
    plt.savefig(results_dir / f"cm_{safe}.png", dpi=150)
    plt.close()
    pd.DataFrame(cm, index=names, columns=names).to_csv(results_dir / f"cm_{safe}.csv",
                                                        index_label="true_label")
    report = classification_report(y_true, y_pred, output_dict=True, **report_args)
    scores = pd.DataFrame.from_dict({name: report[name] for name in names}, orient="index")
    scores.to_csv(results_dir / f"report_{safe}.csv", index_label="class")

    out = results_dir / "results.csv"
    new = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "model", "accuracy", "macro_precision", "macro_recall", "macro_f1", "notes"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), model_name,
                    f"{acc:.4f}", f"{p:.4f}", f"{r:.4f}", f"{f1:.4f}", notes])

    return {"accuracy": acc, "precision": p, "recall": r, "f1": f1}
