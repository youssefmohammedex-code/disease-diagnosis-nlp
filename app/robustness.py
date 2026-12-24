"""Measure top-1 and top-3 accuracy on labeled robustness examples."""

import argparse
import csv
from pathlib import Path

from app.app import MODEL_DIR, SymptomClassifier

ROBUSTNESS_SET = Path(__file__).resolve().parents[1] / "tests" / "robustness_set.csv"


def load_examples(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"text", "expected_label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Robustness CSV must contain text and expected_label columns.")
        examples = []
        for row in reader:
            text = (row["text"] or "").strip()
            label = (row["expected_label"] or "").strip()
            if not text or not label:
                raise ValueError(f"Row {reader.line_num} needs a description and expected label.")
            examples.append((text, label))
    if not examples:
        raise ValueError("The robustness CSV has no examples. Add labeled descriptions or pass another CSV with --csv.")
    return examples


def score_examples(classifier, examples):
    labels = set(classifier.model.config.id2label.values())
    unknown = {expected for _, expected in examples} - labels
    if unknown:
        raise ValueError(f"Expected labels must match checkpoint label names: {', '.join(sorted(unknown))}")

    top_one = top_three = 0
    for offset in range(0, len(examples), 16):
        batch = examples[offset:offset + 16]
        predictions = classifier.top_three([text for text, _ in batch])
        for (_, expected), predicted in zip(batch, predictions):
            top_one += next(iter(predicted)) == expected
            top_three += expected in predicted
    return top_one, top_three


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--csv", type=Path, default=ROBUSTNESS_SET)
    args = parser.parse_args()
    try:
        examples = load_examples(args.csv)
        classifier = SymptomClassifier(args.model_dir)
        top_one, top_three = score_examples(classifier, examples)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    count = len(examples)
    print(f"Top-1 accuracy: {top_one}/{count} ({top_one / count:.1%})")
    print(f"Top-3 accuracy: {top_three}/{count} ({top_three / count:.1%})")


if __name__ == "__main__":
    main()
