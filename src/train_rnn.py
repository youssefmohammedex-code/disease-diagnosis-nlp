"""Train and score the RNN, LSTM, BiLSTM and GRU classifiers."""
import argparse
import csv
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

import evaluate as shared
from matplotlib import pyplot as plt
from rnn_data import (DATA, PAD_ID, ROOT, SEED, Vocab, encode_split, glove_matrix,
                      make_loaders, prepare, read_split, summary)

VARIANTS = {
    "rnn": ("RNN", nn.RNN, False),
    "lstm_random": ("LSTM (random)", nn.LSTM, False),
    "lstm_glove": ("LSTM (GloVe)", nn.LSTM, False),
    "bilstm": ("BiLSTM", nn.LSTM, True),
    "gru": ("GRU", nn.GRU, False),
}
DEFAULT_CONFIG = {"embedding_dim": 100, "hidden_size": 64, "dropout": 0.3, "lr": 0.003}
TUNING_CHANGES = (
    ("embedding_dim", 64), ("hidden_size", 128), ("dropout", 0.15), ("lr", 0.001),
)


class RecurrentClassifier(nn.Module):
    def __init__(self, variant, vocab_size, num_classes, embedding_dim, hidden_size, dropout,
                 embeddings=None):
        super().__init__()
        _, cell, bidirectional = VARIANTS[variant]
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        if embeddings is not None:
            with torch.no_grad():
                self.embedding.weight.copy_(torch.from_numpy(embeddings))
        self.recurrent = cell(embedding_dim, hidden_size, batch_first=True, bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * (1 + bidirectional), num_classes)

    def forward(self, ids, lengths):
        packed = pack_padded_sequence(self.embedding(ids), lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, hidden = self.recurrent(packed)
        if isinstance(hidden, tuple):
            hidden, _ = hidden
        features = torch.cat((hidden[-2], hidden[-1]), dim=1) if self.bidirectional else hidden[-1]
        return self.classifier(self.dropout(features))


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    targets, predictions = [], []
    with nullcontext() if training else torch.no_grad():
        for ids, lengths, labels in loader:
            ids, labels = ids.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(ids, lengths)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            total_loss += loss.item() * len(labels)
            targets.extend(labels.tolist())
            predictions.extend(logits.detach().argmax(dim=1).tolist())
    accuracy = np.mean(np.asarray(targets) == predictions)
    return total_loss / len(targets), float(accuracy), targets, predictions


def build_model(variant, vocab_size, num_classes, config, embeddings=None):
    return RecurrentClassifier(variant, vocab_size, num_classes, config["embedding_dim"],
                               config["hidden_size"], config["dropout"], embeddings)


def fit(variant, config, data, args, device, embeddings=None, seed=SEED):
    # The seed changes the initial weights, dropout and batch order. The data split stays fixed.
    torch.manual_seed(seed)
    loaders = make_loaders(data, batch_size=args.batch_size, seed=seed)
    model = build_model(variant, len(data["vocab"]), data["num_classes"], config, embeddings).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    classes = list(range(data["num_classes"]))
    history = []
    best_score = (-1.0, -1.0)
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy, _, _ = run_epoch(model, loaders["train"], device, optimizer)
        val_loss, val_accuracy, targets, predictions = run_epoch(model, loaders["val"], device)
        val_f1 = float(f1_score(targets, predictions, labels=classes, average="macro", zero_division=0))
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
                        "val_loss": val_loss, "val_accuracy": val_accuracy, "val_macro_f1": val_f1})
        score = (val_f1, val_accuracy)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break
    return state, history, best_epoch, perf_counter() - started


def append_row(path, row):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def plot_curves(path, history, best_epoch, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for split in ("train", "val"):
            ax.plot(epochs, [row[f"{split}_{metric}"] for row in history],
                    label={"train": "Training", "val": "Validation"}[split])
        ax.axvline(best_epoch, color="0.5", linestyle="--", label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
        ax.legend()
    fig.suptitle(model_name)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_seeds(variant, config, data, args, device, embeddings=None):
    """Retrain one selected configuration with every seed and summarize its validation scores."""
    model_name = VARIANTS[variant][0]
    scores = []
    for seed in args.seeds:
        _, history, best_epoch, seconds = fit(variant, config, data, args, device, embeddings, seed)
        metrics = history[best_epoch - 1]
        scores.append((metrics["val_macro_f1"], metrics["val_accuracy"], seconds / len(history)))
        append_row(args.output_dir / "seed_runs.csv", {
            "model": model_name, "seed": seed, **config, "epochs_run": len(history),
            "best_epoch": best_epoch, "val_macro_f1": metrics["val_macro_f1"],
            "val_accuracy": metrics["val_accuracy"], "seconds_per_epoch": round(scores[-1][2], 3)})
    mean, spread = np.mean(scores, axis=0), np.std(scores, axis=0, ddof=1)
    append_row(args.output_dir / "seed_summary.csv", {
        "model": model_name, "seeds": " ".join(map(str, args.seeds)),
        "val_macro_f1_mean": mean[0], "val_macro_f1_std": spread[0],
        "val_accuracy_mean": mean[1], "val_accuracy_std": spread[1],
        "seconds_per_epoch_mean": round(mean[2], 3)})
    print(f"{model_name} over {len(scores)} seeds: val F1 {mean[0]:.4f} +/- {spread[0]:.4f}, "
          f"accuracy {mean[1]:.4f} +/- {spread[1]:.4f}", flush=True)


def train(args, device):
    variants = [name for name in VARIANTS if name != "lstm_glove" or args.glove]
    log_path = args.output_dir / "runs.csv"
    data = prepare(max_len=args.max_len, min_freq=args.min_freq, data_dir=args.data_dir, include_test=False)
    print(summary(data))
    embeddings, coverage = None, None
    if args.glove:
        if not args.glove.is_file():
            raise SystemExit(f"GloVe file not found at {args.glove}. See the recurrent model guide.")
        embeddings, coverage = glove_matrix(data["vocab"], args.glove)
        if not coverage:
            raise SystemExit("No 100-dimensional GloVe vectors matched the training vocabulary.")
        print(f"GloVe covers {coverage:.1%} of the training vocabulary.")

    try:
        args.output_dir.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit(f"{args.output_dir} already exists. Choose a fresh --output-dir.") from None

    selection_path = args.output_dir / "selected.csv"
    for variant in variants:
        model_name = VARIANTS[variant][0]
        configs = [DEFAULT_CONFIG]
        if args.tune:
            configs += [DEFAULT_CONFIG | {key: value} for key, value in TUNING_CHANGES
                        if variant != "lstm_glove" or key != "embedding_dim"]
        best = None
        for config in configs:
            weights = embeddings if variant == "lstm_glove" else None
            state, history, best_epoch, seconds = fit(variant, config, data, args, device, weights)
            metrics = history[best_epoch - 1]
            row = {"model": model_name, **config, "batch_size": args.batch_size,
                   "max_len": data["max_len"], "min_freq": args.min_freq,
                   "seed": SEED, "device": str(device), "threads": args.threads,
                   "epoch_limit": args.epochs, "patience": args.patience,
                   "epochs_run": len(history), "best_epoch": best_epoch,
                   "val_macro_f1": metrics["val_macro_f1"], "val_accuracy": metrics["val_accuracy"],
                   "train_val_seconds": round(seconds, 3),
                   "seconds_per_epoch": round(seconds / len(history), 3),
                   "glove_coverage": coverage if weights is not None else ""}
            append_row(log_path, row)
            print(f"{model_name} {config}: val F1 {row['val_macro_f1']:.4f}, "
                  f"accuracy {row['val_accuracy']:.4f}, {row['seconds_per_epoch']:.3f} s/epoch",
                  flush=True)
            score = (row["val_macro_f1"], row["val_accuracy"])
            if best is None or score > best[0]:
                best = (score, state, history, row)

        _, state, history, row = best
        checkpoint = {"state": state, "config": row, "tokens": data["vocab"].itos,
                      "num_classes": data["num_classes"]}
        path = args.output_dir / f"{variant}.pt"
        staging = path.with_suffix(".tmp")
        torch.save(checkpoint, staging)
        staging.replace(path)
        plot_curves(args.output_dir / f"curves_{variant}.png", history, row["best_epoch"], model_name)
        append_row(selection_path, {"variant": variant, **row})
        if args.seeds:
            # The saved checkpoint stays the SEED run, so a lucky seed is never picked for the test.
            run_seeds(variant, {key: row[key] for key in DEFAULT_CONFIG}, data, args, device,
                      embeddings if variant == "lstm_glove" else None)
    (args.output_dir / "training_complete").touch()


def score_test(args, device):
    if not (args.output_dir / "training_complete").is_file():
        raise SystemExit("No completed recurrent training run found. Specify its --output-dir.")
    results_path = shared.RESULTS / "results.csv"
    scored = set()
    if results_path.exists():
        with results_path.open(newline="", encoding="utf-8") as stream:
            scored = {row["model"] for row in csv.DictReader(stream)}

    pending = [
        (variant, model_name, args.output_dir / f"{variant}.pt")
        for variant, (model_name, _, _) in VARIANTS.items()
        if model_name not in scored and (args.output_dir / f"{variant}.pt").is_file()
    ]
    if not pending:
        raise SystemExit("No unscored recurrent checkpoints found. Train or select the final run first.")

    test = read_split(args.data_dir, "test.csv")
    for variant, model_name, path in pending:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        vocab = Vocab([])
        vocab.itos = checkpoint["tokens"]
        vocab.stoi = {word: index for index, word in enumerate(vocab.itos)}
        split = encode_split(test, vocab, config["max_len"])
        num_classes = checkpoint["num_classes"]
        if set(split["labels"]) != set(range(num_classes)):
            raise SystemExit("The test labels must match the classes from the shared training split.")
        loader = make_loaders({"test": split}, batch_size=config["batch_size"])["test"]
        model = build_model(variant, len(vocab), num_classes, config).to(device)
        model.load_state_dict(checkpoint["state"])
        _, _, targets, predictions = run_epoch(model, loader, device)
        labels_path = args.data_dir / "labels.json" if args.data_dir else None
        shared.evaluate(model_name, targets, predictions, labels_path=labels_path,
                        notes=f"epoch {config['best_epoch']}; val macro F1 {config['val_macro_f1']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help=f"shared processed files (default: {DATA})")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models" / "rnn")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, help="default: 95th percentile of training lengths")
    parser.add_argument("--min-freq", type=int, default=1)
    parser.add_argument("--glove", type=Path, help="100-dimensional GloVe vectors (.txt or .gz)")
    parser.add_argument("--epochs", type=int, default=100,
                        help="upper limit; early stopping normally ends training well before it")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads")
    parser.add_argument("--tune", action="store_true", help="try additional validation configurations")
    parser.add_argument("--seeds", type=int, nargs="+", metavar="SEED",
                        help="also retrain each selected configuration with these seeds")
    parser.add_argument("--evaluate-test", action="store_true", help="score saved final checkpoints once")
    args = parser.parse_args()
    if min(args.batch_size, args.min_freq, args.epochs, args.patience, args.threads) < 1:
        parser.error("batch size, minimum frequency, epochs, patience and threads must be positive")
    if args.max_len is not None and args.max_len < 1:
        parser.error("maximum length must be positive")
    if args.seeds and (len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0):
        parser.error("--seeds needs at least two different non-negative seeds")
    if args.seeds and args.evaluate_test:
        parser.error("--seeds is a training option and can't be combined with --evaluate-test")

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.evaluate_test:
        score_test(args, device)
    else:
        train(args, device)


if __name__ == "__main__":
    main()
