# Recurrent models

The recurrent classifiers map a symptom description to one of the dataset’s 24 labels. This is an educational course project.

## Architecture

```mermaid
flowchart LR
    A["Cleaned text"] --> B["Token IDs and lengths"]
    B --> C["Trainable embedding"]
    C --> D["Packed RNN, LSTM, BiLSTM or GRU"]
    D --> E["Final hidden state"]
    E --> F["Dropout and linear classifier"]
    F --> G["24 class logits"]
```

The vocabulary and padding length come from the training portion of the shared training file. Packing the sequences lets the recurrent layer stop at the final real token. BiLSTM concatenates the final hidden states of the forward and backward passes. Cross-entropy uses the 24 logits directly during training. Applying softmax to the logits gives a distribution over the dataset labels.

- **Plain RNN.** Each step combines the current token embedding with the previous hidden state. During backpropagation, many successive steps can shrink the gradient, making it harder to learn from tokens near the start of a long description.
- **LSTM.** The cell maintains a memory state. Its input, forget and output gates control what gets written, retained and exposed. The additive memory update can preserve gradients across more steps.
- **BiLSTM.** Two LSTMs read the full description in opposite directions. Their combined states give the classifier access to patterns learned from both ends of the text.
- **GRU.** An update gate controls how much of the previous hidden state to retain, and a reset gate controls how much of that state informs the new candidate. A GRU has fewer recurrent parameters than an LSTM of the same width. Compare the measured time per epoch and accuracy on the same device.

The random and GloVe LSTMs share a reference configuration with 100-dimensional embeddings. Both update the embeddings during training. In the GloVe run, tokens covered by GloVe start with pretrained vectors and the remaining tokens start with small random vectors. See [references](references.md).

## Train and select checkpoints

Use the team’s shared `train.csv`, `test.csv` and `labels.json` in `data/processed/`. Download the Wikipedia 2014 and Gigaword 5 vectors and extract `glove.6B.100d.txt` to an ignored location such as `models/`. [Stanford GloVe downloads](https://nlp.stanford.edu/projects/glove/)

```sh
python src/train_rnn.py --glove models/glove.6B.100d.txt --tune
```

This command trains five variants and leaves the test file unopened. It uses Adam with cross-entropy, picks each variant’s checkpoint by validation macro F1, and uses validation accuracy to break ties. Tuning varies embedding size, hidden size, dropout and learning rate one at a time from the reference configuration. GloVe stays at 100 dimensions. Use the matched reference rows in `runs.csv` to compare initialization or compare LSTM and GRU at the same width.

The run writes all validation trials to `models/rnn/runs.csv` and the selected settings to `models/rnn/selected.csv`. It also saves each selected checkpoint and its training and validation curves in the same directory. Use a fresh `--output-dir` for each later experiment. Without `--glove`, the command trains the four randomly initialized variants.

## Repeat the selected settings with several seeds

One run depends partly on luck: the seed sets the initial weights, the dropout and the batch order. With 139 validation descriptions, a single description is worth about 0.7 points of accuracy. Add `--seeds` to retrain each selected configuration with several seeds:

```sh
python src/train_rnn.py --glove models/glove.6B.100d.txt --tune --seeds 42 43 44 45 46 --output-dir models/rnn-seeds
```

`seed_runs.csv` lists every run and `seed_summary.csv` gives the mean and sample standard deviation per model. The data split is the same for every seed, so the spread covers training randomness only. All these scores are validation scores and the test file stays unopened. The checkpoint saved for the test is always the seed 42 run, never the best seed.

Validation results over seeds 42 to 46, using the same CSV mirror and GloVe vectors as the single-run results below:

| Variant | Hidden size | Macro F1 (mean ± std) | Accuracy (mean ± std) | Macro F1 range |
|---|---:|---:|---:|---:|
| LSTM (GloVe) | 128 | 94.5% ± 1.6 | 94.4% ± 1.6 | 92.5–96.4% |
| BiLSTM | 128 | 93.9% ± 0.5 | 93.7% ± 0.6 | 93.3–94.5% |
| LSTM (random) | 128 | 89.3% ± 2.3 | 89.2% ± 2.2 | 85.5–91.5% |
| GRU | 64 | 88.1% ± 2.2 | 87.9% ± 2.5 | 84.1–89.5% |
| Plain RNN | 128 | 70.7% ± 3.5 | 71.5% ± 3.7 | 65.2–74.6% |

- The GloVe LSTM and the BiLSTM are effectively tied, and the BiLSTM varies least between seeds.
- GloVe beat the random LSTM on all five seeds, by 5.2 points of macro F1 on average.
- The gap between the random LSTM and the GRU is smaller than their spread, so these runs do not rank them.
- The plain RNN is far behind the gated models, and longer training does not close the gap (see below).

The settings were selected on seed 42 with the same validation descriptions, so these scores are slightly optimistic. In this run the GloVe LSTM scored 92.35% at the reference settings with seed 42, against the 94.58% reported below. The cause of that difference is not known. The other four variants reproduced their selected validation scores.

### Does the plain RNN need more epochs?

The table above used a limit of 30 epochs, and two of the five plain RNN runs reached it. We repeated the plain RNN tuning and seed runs with a limit of 100 epochs. Patience is the number of epochs without improvement before training stops.

| Epoch limit | Patience | Macro F1 (mean ± std) | Accuracy (mean ± std) | Longest run |
|---:|---:|---:|---:|---:|
| 30 | 5 | 70.7% ± 3.5 | 71.5% ± 3.7 | 30 epochs |
| 100 | 5 | 70.7% ± 3.5 | 71.5% ± 3.7 | 33 epochs |
| 100 | 10 | 72.5% ± 2.3 | 73.0% ± 2.8 | 64 epochs |

Raising the limit alone changed no score, because early stopping ended every run by epoch 33 at the same best epoch. Doubling the patience as well added 1.8 points of macro F1 on average, mostly from seed 44, which had stopped at epoch 14. That is within the spread between seeds. The plain RNN stays more than 15 points behind the GRU, which used a patience of 5. The default limit is now 100 epochs and the default patience is still 5 for every model.

## Do the gates help more on long descriptions?

If the plain RNN lost information over many steps, the lead of the gated models should grow with description length. We tested this with 5-fold cross-validation on the training file and three seeds (42 to 44), because the validation slice has only 41 long descriptions. Every one of the 922 training descriptions was predicted by models that had not seen it. All models used hidden size 128, dropout 0.3 and learning rate 0.003. The three groups split the descriptions by their number of cleaned words.

```sh
python src/compare_lengths.py --glove models/glove.6B.100d.txt --workers 6
```

| Variant | Short (3–14 words) | Medium (15–17) | Long (18–26) | Lead over plain RNN, short → long |
|---|---:|---:|---:|---:|
| LSTM (GloVe) | 89.0% | 91.5% | 93.4% | 32.3 → 23.7 points |
| BiLSTM | 86.2% | 88.9% | 92.8% | 29.6 → 23.0 points |
| LSTM (random) | 83.3% | 85.3% | 89.2% | 26.7 → 19.4 points |
| GRU | 80.6% | 86.5% | 89.0% | 23.9 → 19.2 points |
| Plain RNN | 56.7% | 66.1% | 69.8% | |

![Cross-validated accuracy for short, medium and long descriptions](figures/rnn_accuracy_by_length.png)

The lead did not grow. Every model, the plain RNN included, was more accurate on long descriptions, and the gated models led by at least 19 points in every group.

The groups also contain different mixes of diseases. When the 22 diseases found in both the short and the long group count equally, length makes little difference: the plain RNN scores 62.5% on short and 63.3% on long descriptions, and the lead of the gated models changes by less than 3 points in either direction.

So the gated models are clearly better on this dataset, but these results do not show that long descriptions are the reason. The longest description has only 26 cleaned words, and the models read at most about 22 of them, so this dataset cannot test how the plain RNN behaves on much longer text.

## Evaluate once on the shared test split

After the team selects the final run, point this command at its checkpoint directory. The shared evaluator writes accuracy, macro precision, recall and F1 to `results/results.csv` and saves a confusion matrix for each model. The command skips model names already recorded in that CSV.

```sh
python src/train_rnn.py --evaluate-test
```

## Results on the locally reproduced split

The local run used `src/preprocess.py` with a public mirror of the Symptom2Disease CSV and used the Gensim distribution of the 100-dimensional Wikipedia 2014 and Gigaword 5 vectors. Preprocessing retained 1,153 unique descriptions across 24 labels. The resulting split had 783 training, 139 validation and 231 held-out descriptions. The team’s frozen files are still needed to confirm these scores for the shared comparison. [CSV mirror](https://github.com/SayamAlt/Symptoms-Disease-Text-Classification) · [GloVe distribution](https://github.com/piskvorky/gensim-data)

| Variant | Validation macro F1 | Held-out accuracy | Held-out macro F1 |
|---|---:|---:|---:|
| Plain RNN | 71.78% | 68.40% | 68.59% |
| LSTM (random) | 89.42% | 90.91% | 90.90% |
| LSTM (GloVe) | 94.58% | 93.51% | 93.71% |
| BiLSTM | 93.25% | 93.51% | 93.72% |
| GRU | 88.70% | 85.28% | 85.63% |

The 100-dimensional vectors covered 97.7% of training vocabulary. At the matched settings, the GloVe LSTM reached 94.58% validation macro F1 and the randomly initialized LSTM reached 87.96%. With the same settings and two CPU threads, GRU took 0.198 seconds per training-plus-validation epoch and reached 88.49% validation accuracy. Random LSTM took 0.214 seconds per epoch and reached 87.77%. These timings are single-run measurements.

The generated checkpoints, trial log and learning curves are in `models/rnn/`. The reproduced held-out scores and confusion matrices are in `runs/reproduced-results/`.

## Presentation

- Show the common architecture and explain how the gates change the recurrent state.
- Compare random and GloVe initialization using the matched validation rows. Compare GRU and LSTM using validation accuracy and seconds per epoch on the same machine.
- Use the selected learning curves and held-out confusion matrices to explain the results. Use the same test accuracy and macro F1 values as the team comparison table.
