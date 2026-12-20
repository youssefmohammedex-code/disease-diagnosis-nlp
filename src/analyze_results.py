"""Rank shared scores and summarize common test errors using training vocabulary."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from evaluate import RESULTS, label_names, model_slug, plt
from rnn_data import DATA, read_split

METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
BASELINE = "TF-IDF + LogReg"


def shared_terms(train, names):
    model = TfidfVectorizer(ngram_range=(1, 2))
    vectors = model.fit_transform(train["clean_text"])
    means = {name: np.asarray(vectors[train["label"].to_numpy() == label].mean(axis=0)).ravel()
             for label, name in enumerate(names)}
    terms = model.get_feature_names_out()

    def overlap(first, second):
        similarities = np.minimum(means[first], means[second])
        order = np.argsort(-similarities, kind="stable")[:5]
        return ", ".join(terms[index] for index in order if similarities[index] > 0)

    return overlap


def top_errors(cm, overlap, limit):
    rows = []
    for actual, counts in cm.iterrows():
        support = int(counts.sum())
        for predicted, count in counts.items():
            if actual != predicted and count:
                rows.append({"true_label": actual, "predicted_label": predicted, "count": int(count),
                             "true_class_support": support, "share_of_true_class": count / support,
                             "shared_training_terms": overlap(actual, predicted)})
    rows.sort(key=lambda row: (-row["count"], -row["share_of_true_class"],
                               row["true_label"], row["predicted_label"]))
    columns = ["true_label", "predicted_label", "count", "true_class_support",
               "share_of_true_class", "shared_training_terms"]
    return pd.DataFrame(rows[:limit], columns=columns)


def analyze(results_dir, data_dir, output, limit):
    results_path = results_dir / "results.csv"
    if not results_path.is_file():
        raise SystemExit(f"Missing {results_path}. Score the final models first.")
    scored = pd.read_csv(results_path)
    if scored.empty:
        raise SystemExit(f"No scores in {results_path}.")
    # Shared evaluation overwrites each model's matrix and appends its score.
    scores = (scored.drop_duplicates(subset="model", keep="last")
              .sort_values(["macro_f1", "accuracy", "model"], ascending=[False, False, True]))
    output.mkdir(parents=True, exist_ok=True)
    scores[["model", *METRICS]].to_csv(output / "model_comparison.csv", index=False)

    ordered = scores.iloc[::-1].set_index("model")
    fig, ax = plt.subplots(figsize=(9, max(4, 0.55 * len(ordered) + 1.5)), layout="constrained")
    (ordered[["accuracy", "macro_f1"]] * 100).plot.barh(ax=ax, color=["#9bbecb", "#17657b"])
    ax.set(xlabel="Held-out score (%)", ylabel="", xlim=(0, 100), title="Model comparison")
    ax.legend(["Accuracy", "Macro F1"], loc="lower right")
    fig.savefig(output / "model_comparison.png", dpi=150)
    plt.close(fig)

    labels = label_names(data_dir / "labels.json")
    if labels is None:
        raise SystemExit("Place labels.json beside train.csv before analyzing errors.")
    overlap = shared_terms(read_split(data_dir, "train.csv"), labels)
    best = scores.iloc[0]["model"]
    for role, name in (("baseline", BASELINE), ("best", best)):
        path = results_dir / f"cm_{model_slug(name)}.csv"
        if not path.is_file():
            print(f"Error analysis for {role} ({name}) needs {path}.")
            continue
        cm = pd.read_csv(path, index_col="true_label")
        if list(cm.index) != labels or list(cm.columns) != labels:
            raise SystemExit(f"{path} does not match the shared label mapping.")
        errors = top_errors(cm, overlap, limit)
        errors.insert(0, "model", name)
        errors.to_csv(output / f"{role}_errors.csv", index=False)
    print(f"Highest recorded macro F1: {best}")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--top-errors", type=int, default=10)
    args = parser.parse_args()
    if args.top_errors < 1:
        parser.error("--top-errors must be positive")
    analyze(args.results_dir, args.data_dir, args.output_dir or args.results_dir / "analysis",
            args.top_errors)


if __name__ == "__main__":
    main()
