"""Train the transformer candidates or score the saved winner on the shared test set."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "transformer"
SEED = 42
VALIDATION_FRACTION = 0.15
MODEL_IDS = {
    "DistilBERT": "distilbert/distilbert-base-uncased",
    "Bio_ClinicalBERT": "emilyalsentzer/Bio_ClinicalBERT",
}


def read_split(name):
    path = DATA / f"{name}.csv"
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Use Member A's shared processed split.")
    return pd.read_csv(path, usecols=["text", "label"])


def make_dataset(frame, tokenizer):
    dataset = Dataset.from_pandas(frame, preserve_index=False).rename_column("label", "labels")
    return dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True),
        batched=True,
        remove_columns=["text"],
    )


def metrics(prediction):
    predicted = np.argmax(prediction.predictions, axis=-1)
    return {
        "accuracy": accuracy_score(prediction.label_ids, predicted),
        "macro_f1": f1_score(prediction.label_ids, predicted, average="macro", zero_division=0),
    }


def fit_candidate(name, train, validation, labels, args, run_dir):
    model_id = MODEL_IDS[name]
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        model_max_length=args.max_length,
        do_lower_case=name == "DistilBERT",
    )
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=len(labels),
        id2label=labels,
        label2id={label: label_id for label_id, label in labels.items()},
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(run_dir),
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            save_total_limit=1,
            save_only_model=True,
            fp16=args.fp16,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            report_to="none",
            seed=SEED,
        ),
        train_dataset=make_dataset(train, tokenizer),
        eval_dataset=make_dataset(validation, tokenizer),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=metrics,
    )
    trainer.train()
    score = trainer.evaluate()
    checkpoint = Path(trainer.state.best_model_checkpoint).name
    best_step = int(checkpoint.rsplit("-", 1)[1])
    best_epoch = next(
        entry["epoch"] for entry in trainer.state.log_history
        if entry["step"] == best_step and "eval_macro_f1" in entry
    )
    export = run_dir / "export"
    trainer.save_model(str(export))
    return export, {
        "macro_f1": score["eval_macro_f1"],
        "accuracy": score["eval_accuracy"],
        "best_epoch": best_epoch,
    }


def train_models(args, labels):
    if args.output_dir.exists():
        raise SystemExit(f"{args.output_dir} already exists. Choose a new --output-dir.")
    frame = read_split("train")
    train, validation = train_test_split(
        frame,
        test_size=VALIDATION_FRACTION,
        stratify=frame["label"],
        random_state=SEED,
    )

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".transformer-", dir=args.output_dir.parent) as temporary:
        exports = {}
        scores = {}
        for name in args.models:
            exports[name], scores[name] = fit_candidate(
                name, train, validation, labels, args, Path(temporary) / name
            )
        winner = max(scores, key=lambda name: (scores[name]["macro_f1"], scores[name]["accuracy"]))
        export = exports[winner]
        summary = {
            "selected_model": winner,
            "base_checkpoint": MODEL_IDS[winner],
            "validation_scores": scores,
            "seed": SEED,
            "validation_fraction": VALIDATION_FRACTION,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "fp16": args.fp16,
        }
        (export / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        export.rename(args.output_dir)
    print(f"Saved {winner} to {args.output_dir}. See selection.json for validation scores.")


def score_test(args, labels):
    from evaluate import RESULTS, already_scored, evaluate

    selection = args.output_dir / "selection.json"
    if not selection.is_file():
        raise SystemExit(f"Missing {selection}. Train and save a transformer first.")
    selected = json.loads(selection.read_text(encoding="utf-8"))
    name = selected["selected_model"]
    if already_scored(name, RESULTS):
        raise SystemExit(f"{name} is already recorded in {RESULTS / 'results.csv'}.")
    tokenizer = AutoTokenizer.from_pretrained(args.output_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.output_dir, local_files_only=True)
    if model.config.id2label != labels:
        raise SystemExit("Checkpoint labels differ from the shared labels.json. Check the data version.")
    test = read_split("test")
    with TemporaryDirectory(prefix="transformer-test-") as temporary:
        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=temporary, per_device_eval_batch_size=args.batch_size, report_to="none"
            ),
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer),
        )
        prediction = trainer.predict(make_dataset(test, tokenizer))
    notes = f"validation-selected checkpoint, seed {selected['seed']}"
    evaluate(name, prediction.label_ids, np.argmax(prediction.predictions, axis=-1), notes=notes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODEL_IDS, default=list(MODEL_IDS))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--fp16", action="store_true", help="use mixed precision on a CUDA GPU")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")
    if not 1 <= args.max_length <= 512:
        parser.error("max length must be between 1 and 512")

    label_path = DATA / "labels.json"
    if not label_path.is_file():
        parser.exit(1, f"Missing {label_path}. Use Member A's shared label mapping.\n")
    labels = {
        int(label_id): name
        for label_id, name in json.loads(label_path.read_text(encoding="utf-8")).items()
    }
    if args.evaluate_test:
        score_test(args, labels)
    else:
        train_models(args, labels)


if __name__ == "__main__":
    main()
