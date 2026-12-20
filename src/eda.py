"""Audit Symptom2Disease and explore the approved training file."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from evaluate import RESULTS, label_names, plt
from preprocess import RAW, read_dataset
from rnn_data import DATA, SEED, read_split
from wordcloud import WordCloud


def analyze(raw_path, data_dir, output):
    rows, quality = read_dataset(raw_path)
    train = read_split(data_dir, "train.csv")
    labels = label_names(data_dir / "labels.json")
    if labels is None:
        raise SystemExit("Place labels.json beside train.csv before running EDA.")
    train["disease"] = train["label"].map(dict(enumerate(labels)))
    if train["disease"].isna().any():
        raise SystemExit("Training labels do not match labels.json.")
    output.mkdir(parents=True, exist_ok=True)
    class_counts = rows["label"].value_counts().sort_index().rename("unique_dataset_examples")
    train_counts = train["disease"].value_counts().rename("training_examples")
    counts = class_counts.to_frame().join(train_counts).fillna(0).astype(int)
    counts.to_csv(output / "class_counts.csv", index_label="disease")
    raw_lengths = train["text"].str.split().str.len()
    clean_lengths = train["clean_text"].str.split().str.len()
    quality["empty_clean_training_rows"] = int((clean_lengths == 0).sum())
    quality["training_examples"] = len(train)
    quality["training_words"] = {name: {"median": float(lengths.median()),
                                        "p95": float(lengths.quantile(0.95)),
                                        "max": int(lengths.max())}
                                 for name, lengths in (("raw", raw_lengths), ("clean", clean_lengths))}
    (output / "data_audit.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    counts.sort_values("unique_dataset_examples").plot.barh(ax=ax, color=["#a7c7d4", "#17657b"])
    ax.set(xlabel="Descriptions", ylabel="", title="Unique descriptions by disease")
    ax.legend(["Full dataset", "Training split"])
    fig.savefig(output / "class_counts.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.hist([raw_lengths, clean_lengths], bins=24, color=["#a7c7d4", "#17657b"],
            label=["Raw text", "Cleaned text"])
    ax.set(xlabel="Words per description", ylabel="Training descriptions", title="Training text lengths")
    ax.legend()
    fig.savefig(output / "text_lengths.png", dpi=150)
    plt.close(fig)

    with (output / "top_words.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["disease", "word", "count"])
        groups = train.groupby("disease", sort=True)
        fig, axes = plt.subplots((len(groups) + 3) // 4, 4, squeeze=False,
                                 figsize=(14, 2.5 * ((len(groups) + 3) // 4)), layout="constrained")
        for ax in axes.flat:
            ax.axis("off")
        for ax, (disease, texts) in zip(axes.flat, groups["clean_text"]):
            frequencies = Counter(token for text in texts for token in text.split())
            writer.writerows((disease, word, count) for word, count in frequencies.most_common(15))
            ax.set_title(disease)
            if frequencies:
                cloud = WordCloud(width=480, height=270, background_color="white", max_words=30,
                                  random_state=SEED).generate_from_frequencies(frequencies)
                ax.imshow(cloud, interpolation="bilinear")
        fig.savefig(output / "word_clouds.png", dpi=140)
        plt.close(fig)
    return quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "eda")
    args = parser.parse_args()
    print(json.dumps(analyze(args.raw, args.data_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
