"""RNN models: LSTM, BiLSTM, GRU.

Owner: Member B.   Run: python src/train_rnn.py

Data pipeline (done, see src/rnn_data.py):
  prepare() -> vocab, max_len, and train/val/test arrays (ids, lengths, labels)
  make_loaders() -> PyTorch DataLoaders yielding (ids, lengths, labels)
  glove_matrix() -> pretrained embedding weights (put glove.6B.100d.txt somewhere git-ignored)

Still to do (Member B):
  1. Model class: Embedding(len(vocab), dim, padding_idx=PAD_ID) -> LSTM/GRU (bidirectional option)
     -> dropout -> Linear(hidden, num_classes). Use pack_padded_sequence with `lengths`.
  2. Training loop: Adam, CrossEntropyLoss, early stopping on validation macro-F1, keep the best weights.
  3. Runs: LSTM (random emb), LSTM (GloVe), BiLSTM, GRU. Log every run's settings and val score.
  4. Curves: train/val loss and accuracy per epoch -> results/curves_<model>.png
  5. Test set ONCE per final model: evaluate("<model name>", y_test, y_pred)
"""
import argparse

from rnn_data import glove_matrix, make_loaders, prepare, summary
from evaluate import evaluate  # noqa: F401  (use for the final test-set score)

SEED = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=None, help="default: 95th percentile of train lengths")
    parser.add_argument("--min-freq", type=int, default=1)
    parser.add_argument("--glove", default=None, help="path to glove.6B.100d.txt (optional)")
    args = parser.parse_args()

    data = prepare(max_len=args.max_len, min_freq=args.min_freq)
    print(summary(data))

    embeddings = None
    if args.glove:
        embeddings, coverage = glove_matrix(data["vocab"], args.glove)
        print(f"GloVe covers {coverage:.1%} of the vocabulary")

    loaders = make_loaders(data, batch_size=args.batch_size)
    ids, lengths, labels = next(iter(loaders["train"]))
    print(f"first train batch: ids {tuple(ids.shape)}, lengths {tuple(lengths.shape)}, labels {tuple(labels.shape)}")

    # TODO (Member B): build the model(s), train with early stopping, plot curves, evaluate(...) on test once
    _ = embeddings
    print("Data pipeline ready. Model training not written yet.")


if __name__ == "__main__":
    main()
