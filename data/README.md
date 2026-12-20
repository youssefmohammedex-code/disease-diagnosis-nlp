# Data

## Download

1. Go to Kaggle and search for **"Symptom2Disease"** (dataset by Niyar R Barman).
2. Download `Symptom2Disease.csv`.
3. Put it at `data/raw/Symptom2Disease.csv`.

The file has two useful columns: `label` (the disease name) and `text` (the symptom description).

## Processed files

`python src/preprocess.py` creates:

- `data/processed/train.csv`: 80%, stratified, seed 42
- `data/processed/test.csv`: 20%, stratified, seed 42
- `data/processed/labels.json`: mapping from label id to disease name

Each file has these columns: `text` (raw, used by BERT), `clean_text` (cleaned, used by the baseline and RNNs) and `label` (an integer id).

The raw and processed CSVs are git-ignored. Use Member A's frozen files for the official run. Local runs of `preprocess.py` can reproduce the split with the same raw input, preprocessing configuration and dependency versions.

`python src/eda.py` reports duplicate and empty rows, class counts, training text lengths, frequent words by label, and word clouds. `python src/baseline.py --compare-lemmatization` compares the frozen cleaning with WordNet on a validation slice of `train.csv`. See the [Member A workflow](../docs/member-a.md).
