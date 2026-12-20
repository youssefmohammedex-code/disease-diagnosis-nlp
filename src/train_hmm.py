"""Tune and score one categorical HMM per disease on the shared split."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from hmmlearn.hmm import CategoricalHMM
from sklearn.metrics import accuracy_score, f1_score

import evaluate as shared
from rnn_data import DATA, ROOT, SEED, UNK_ID, Vocab, load_splits, read_split

MODEL_NAME = "HMM"


def observation(text, vocab):
    return np.asarray(vocab.encode(text) or [UNK_ID], dtype=np.int64).reshape(-1, 1)


def fit_models(train, vocab, states, iterations):
    models = {}
    for label, examples in train.groupby("label", sort=True):
        sequences = [observation(text, vocab) for text in examples["clean_text"]]
        # Positive pseudocounts give unseen tokens (including UNK) nonzero probability.
        model = CategoricalHMM(n_components=states, n_features=len(vocab),
                               startprob_prior=1.1, transmat_prior=1.1, emissionprob_prior=1.1,
                               n_iter=iterations, random_state=SEED)
        model.fit(np.concatenate(sequences), lengths=[len(seq) for seq in sequences])
        models[int(label)] = model
    return models


def predict(texts, vocab, models):
    predictions = []
    for text in texts:
        sequence = observation(text, vocab)
        predictions.append(max(models, key=lambda label: models[label].score(sequence)))
    return predictions


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_checkpoint(data_dir, checkpoint, candidates=range(2, 9), iterations=40):
    if checkpoint.exists():
        raise SystemExit(f"{checkpoint} already exists. Choose a different --checkpoint to retune.")
    train_path = data_dir / "train.csv"
    train, validation, _ = load_splits(data_dir=data_dir, include_test=False)
    train_digest = file_digest(train_path)
    vocab = Vocab(train["clean_text"])
    trials = []
    for states in candidates:
        models = fit_models(train, vocab, states, iterations)
        predictions = predict(validation["clean_text"], vocab, models)
        macro_f1 = f1_score(validation["label"], predictions, labels=list(models), average="macro",
                            zero_division=0)
        trial = {"states": states, "macro_f1": float(macro_f1),
                 "accuracy": float(accuracy_score(validation["label"], predictions))}
        trials.append(trial)
        print(f"{states} states: validation macro F1 {macro_f1:.4f}, accuracy {trial['accuracy']:.4f}",
              flush=True)

    selected = max(trials, key=lambda row: (row["macro_f1"], row["accuracy"], -row["states"]))
    # Once tuning is complete, fit the selected configuration to all of train.csv.
    final_train = read_split(data_dir, "train.csv")
    if file_digest(train_path) != train_digest:
        raise SystemExit("train.csv changed during tuning. Restart with a stable training file.")
    final_vocab = Vocab(final_train["clean_text"])
    models = fit_models(final_train, final_vocab, selected["states"], iterations)
    parameters = {
        label: {"startprob": model.startprob_.tolist(), "transmat": model.transmat_.tolist(),
                "emissionprob": model.emissionprob_.tolist()}
        for label, model in models.items()
    }
    payload = {"tokens": final_vocab.itos, "selected": selected, "validation_trials": trials,
               "iterations": iterations, "train_sha256": train_digest,
               "label_names": shared.label_names(data_dir / "labels.json"), "parameters": parameters}
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=checkpoint.parent, delete=False)
    staging = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, indent=2)
        if checkpoint.exists():
            raise SystemExit(f"{checkpoint} was created during training. Choose a different --checkpoint.")
        staging.replace(checkpoint)
    finally:
        staging.unlink(missing_ok=True)
    print(f"Selected {selected['states']} states. Checkpoint: {checkpoint}")
    return payload


def score_checkpoint(data_dir, checkpoint, results_dir):
    if shared.already_scored(MODEL_NAME, results_dir):
        raise SystemExit(f"{MODEL_NAME} is already recorded in {results_dir / 'results.csv'}.")
    if not checkpoint.is_file():
        raise SystemExit(f"No checkpoint at {checkpoint}. Run HMM training first.")
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    labels_path = data_dir / "labels.json"
    if (file_digest(data_dir / "train.csv") != payload["train_sha256"]
            or shared.label_names(labels_path) != payload["label_names"]):
        raise SystemExit("The shared train.csv or label mapping differs from the HMM training files.")

    vocab = Vocab([])
    vocab.itos = payload["tokens"]
    vocab.stoi = {word: idx for idx, word in enumerate(vocab.itos)}
    models = {}
    selected = payload["selected"]
    for label, params in payload["parameters"].items():
        model = CategoricalHMM(n_components=selected["states"], n_features=len(vocab))
        model.startprob_ = np.asarray(params["startprob"])
        model.transmat_ = np.asarray(params["transmat"])
        model.emissionprob_ = np.asarray(params["emissionprob"])
        models[int(label)] = model
    test = read_split(data_dir, "test.csv")
    if set(test["label"]) != set(models):
        raise SystemExit("The held-out labels differ from the HMM training classes.")
    return shared.evaluate(MODEL_NAME, test["label"], predict(test["clean_text"], vocab, models),
                           notes=f"{selected['states']} states; validation macro F1 {selected['macro_f1']:.4f}",
                           labels_path=labels_path, results_dir=results_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--results-dir", type=Path, default=shared.RESULTS)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "hmm" / "checkpoint.json")
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.evaluate_test:
        score_checkpoint(args.data_dir, args.checkpoint, args.results_dir)
    else:
        train_checkpoint(args.data_dir, args.checkpoint, iterations=args.iterations)


if __name__ == "__main__":
    main()
