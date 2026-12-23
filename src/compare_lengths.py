"""Compare the recurrent models on short, medium and long descriptions.

Owner: Member B. Uses only train.csv, so the test file stays unopened.

The validation slice has too few long descriptions to compare, so this uses cross-validation:
every training description is predicted by models that never saw it. Each fold keeps its own
validation slice for early stopping. All models share one configuration, so only the recurrent
layer (and the GloVe start) differs.

Run:  python src/compare_lengths.py --glove models/glove.6B.100d.txt --workers 4
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from evaluate import plt
from rnn_data import (ROOT, SEED, VAL_SIZE, Vocab, choose_max_len, encode_split, glove_matrix,
                      make_loaders, read_split, tokenize)
from train_rnn import DEFAULT_CONFIG, VARIANTS, build_model, fit, run_epoch

# Hidden size 128 was selected for four of the five models. Using it for all keeps the comparison fair.
CONFIG = DEFAULT_CONFIG | {"hidden_size": 128}
BINS = ["short", "medium", "long"]
COLORS = {"rnn": "#257de0", "lstm_random": "#f47230", "lstm_glove": "#00b894",
          "bilstm": "#f2a600", "gru": "#ee7fac"}


def length_bins(lengths):
    """Split into three groups of similar size. Returns the group names and the two cut points."""
    low, high = np.quantile(lengths, [1 / 3, 2 / 3])
    return np.where(lengths <= low, "short", np.where(lengths <= high, "medium", "long")), (low, high)


def predict_fold(variant, seed, fold, train, held_out, num_classes, args):
    """Train on one fold's training part and predict its held-out descriptions."""
    torch.set_num_threads(args.threads)
    fit_rows, val_rows = train_test_split(train, test_size=VAL_SIZE, stratify=train["label"], random_state=SEED)
    vocab = Vocab(fit_rows["clean_text"])
    max_len = choose_max_len(fit_rows["clean_text"])
    data = {"vocab": vocab, "num_classes": num_classes,
            "train": encode_split(fit_rows, vocab, max_len), "val": encode_split(val_rows, vocab, max_len)}
    weights = glove_matrix(vocab, args.glove)[0] if variant == "lstm_glove" else None
    state, _, _, _ = fit(variant, CONFIG, data, args, "cpu", weights, seed)
    model = build_model(variant, len(vocab), num_classes, CONFIG)
    model.load_state_dict(state)
    loader = make_loaders({"test": encode_split(held_out, vocab, max_len)}, args.batch_size)["test"]
    _, _, labels, predictions = run_epoch(model, loader, "cpu")
    return pd.DataFrame({"row": held_out.index, "variant": variant, "seed": seed, "fold": fold,
                         "label": labels, "predicted": predictions})


def collect(train, variants, args):
    folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=SEED).split(train, train["label"]))
    num_classes = int(train["label"].max()) + 1
    jobs = [(variant, seed, fold, train.iloc[fit_index], train.iloc[held_index], num_classes, args)
            for variant in variants for seed in args.seeds for fold, (fit_index, held_index) in enumerate(folds)]
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for done in as_completed([pool.submit(predict_fold, *job) for job in jobs]):
            results.append(done.result())
            print(f"{len(results)}/{len(jobs)} runs finished", flush=True)
    return pd.concat(results).sort_values(["variant", "seed", "row"]).reset_index(drop=True)


def summarize(predictions, bins, samples=2000):
    """Accuracy per length group, and how much each model's lead over the plain RNN grows from short to long.

    The 95% intervals resample descriptions. The same resampled descriptions are used for every
    model, because the models are compared on the same texts.
    """
    correct = (predictions.assign(correct=predictions["label"] == predictions["predicted"])
               .groupby(["row", "variant"])["correct"].mean().unstack())
    bins = np.asarray(bins)[correct.index]
    rng = np.random.default_rng(SEED)
    means, draws = {}, {}
    for name in BINS:
        values = correct[bins == name]
        picks = rng.integers(len(values), size=(samples, len(values)))
        means[name] = values.mean()
        draws[name] = pd.DataFrame(values.to_numpy()[picks].mean(axis=1), columns=correct.columns)

    def interval(sample):
        return dict(zip(("low", "high"), np.quantile(sample, [0.025, 0.975])))

    accuracy = pd.DataFrame([{"variant": variant, "length": name, "descriptions": int((bins == name).sum()),
                              "accuracy": means[name][variant], **interval(draws[name][variant])}
                             for variant in correct.columns for name in BINS])
    leads = []
    for variant in correct.columns.drop("rnn"):
        lead = {name: means[name][variant] - means[name]["rnn"] for name in BINS}
        sample = {name: draws[name][variant] - draws[name]["rnn"] for name in BINS}
        leads.append({"variant": variant, **{f"lead_{name}": lead[name] for name in BINS},
                      "growth": lead["long"] - lead["short"], **interval(sample["long"] - sample["short"])})
    return accuracy, pd.DataFrame(leads)


def same_disease_accuracy(predictions, bins):
    """Short and long accuracy with every disease counted equally.

    Some diseases mostly have long descriptions, so the plain groups also differ in disease mix.
    This keeps the diseases that appear in both groups and averages over diseases.
    """
    rows = predictions.assign(correct=predictions["label"] == predictions["predicted"],
                              length=np.asarray(bins)[predictions["row"]])
    table = rows.groupby(["variant", "label", "length"])["correct"].mean().unstack()[["short", "long"]].dropna()
    result = table.groupby("variant").mean()
    result.insert(0, "diseases", table.groupby("variant").size())
    return result.reset_index()


def plot(accuracy, labels, path):
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    names = [name for name in VARIANTS if name in set(accuracy["variant"])]
    for index, variant in enumerate(names):
        rows = accuracy[accuracy["variant"] == variant].set_index("length").loc[BINS]
        x = np.arange(len(BINS)) + (index - (len(names) - 1) / 2) * 0.07
        values = rows["accuracy"] * 100
        ax.errorbar(x, values, yerr=[values - rows["low"] * 100, rows["high"] * 100 - values],
                    color=COLORS[variant], marker="osD^v"[index], markersize=8, linewidth=2,
                    elinewidth=1, label="Plain RNN" if variant == "rnn" else VARIANTS[variant][0])
    ax.set_xticks(range(len(BINS)), labels)
    ax.set(ylabel="Accuracy (%)", ylim=(0, 100), title="Accuracy by description length")
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", frameon=False, ncols=3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models" / "rnn-lengths")
    parser.add_argument("--glove", type=Path, help="100-dimensional GloVe vectors; adds the GloVe LSTM")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--workers", type=int, default=1, help="runs trained at the same time")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads per run")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    if args.folds < 2 or min(args.workers, args.threads, args.batch_size, args.epochs, args.patience) < 1:
        parser.error("use at least 2 folds and positive values for the other settings")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be different from each other")
    if args.glove and not args.glove.is_file():
        parser.error(f"GloVe file not found at {args.glove}")
    if args.output_dir.exists():
        raise SystemExit(f"{args.output_dir} already exists. Choose a fresh --output-dir.")

    train = read_split(args.data_dir, "train.csv")
    lengths = train["clean_text"].map(lambda text: len(tokenize(text))).to_numpy()
    bins, (low, high) = length_bins(lengths)
    variants = [name for name in VARIANTS if name != "lstm_glove" or args.glove]
    predictions = collect(train, variants, args)
    accuracy, leads = summarize(predictions, bins)

    args.output_dir.mkdir(parents=True)
    predictions.assign(words=lengths[predictions["row"]], length=bins[predictions["row"]]).to_csv(
        args.output_dir / "predictions.csv", index=False)
    accuracy.to_csv(args.output_dir / "accuracy_by_length.csv", index=False)
    leads.to_csv(args.output_dir / "lead_over_plain_rnn.csv", index=False)
    same_disease = same_disease_accuracy(predictions, bins)
    same_disease.to_csv(args.output_dir / "same_disease_accuracy.csv", index=False)
    labels = [f"{name.capitalize()}\n{lengths[bins == name].min()}–{lengths[bins == name].max()} words, "
              f"n = {(bins == name).sum()}" for name in BINS]
    plot(accuracy, labels, args.output_dir / "accuracy_by_length.png")
    print(accuracy.round(4).to_string(index=False))
    print("\nLead over the plain RNN, and its growth from short to long (95% interval)")
    print(leads.round(4).to_string(index=False))
    print("\nAccuracy with every disease counted equally")
    print(same_disease.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
