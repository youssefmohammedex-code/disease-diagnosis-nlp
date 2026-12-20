# Member A workflow

Run the commands below from the repository root. Install the project requirements and the NLTK corpora.

```sh
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
```

## Dataset and exploration

Use the shared `train.csv`, `test.csv`, and `labels.json` in `data/processed/`. For a local reproduction, place the original Kaggle CSV in `data/raw/` and write the processed files to an isolated directory. The script trims the raw text and labels, removes empty rows and duplicate descriptions, keeps the text needed by the Transformer, and creates a stratified 80/20 split with seed 42. The audit reports conflicting labels on duplicate text for review.

```sh
python src/preprocess.py --output-dir runs/reproduced-data
python src/eda.py --data-dir runs/reproduced-data --output-dir runs/reproduced-eda
python src/baseline.py --data-dir runs/reproduced-data --results-dir runs/reproduced-baseline --compare-lemmatization
```

EDA produces a data audit, class counts, the raw/cleaned training-length histogram, the most frequent training words per disease, and word clouds. Lemmatization uses the same training and validation rows for both runs. It keeps the default cleaning used by the frozen data. To materialize the WordNet variant separately, run `python src/preprocess.py --lemmatize --output-dir runs/lemmatized-data`.

## HMM and held-out scoring

```sh
python src/train_hmm.py
python src/baseline.py
python src/train_hmm.py --evaluate-test
```

HMM training opens only `train.csv`. It uses a stratified validation slice to select 2–8 hidden states by macro F1, breaks ties on accuracy, then prefers fewer states if both scores tie. It refits the selected configuration on all training rows. The checkpoint at `models/hmm/checkpoint.json` stores the vocabulary, categorical probabilities, and every validation score. Test evaluation checks that the checkpoint matches the training file and label mapping. Both Member A scoring commands skip a second score for the same model in the selected results directory.

Use `--data-dir`, `--checkpoint` (HMM), and `--results-dir` to keep reproduced experiments isolated from official scores. Record which split each result came from before combining model rows.

## Comparison and report

```sh
python src/analyze_results.py
```

This reads `results/results.csv` and produces a ranked CSV and a bar chart under `results/analysis/`. It also extracts the baseline and top model's most frequent directional errors from their labeled confusion-matrix CSVs. The shared training terms suggest possible overlap in wording. Use the confusion matrix and examples to assess those patterns.

See the [assembled team report](../report/final_report.md) for the reproduced comparison and the status of the official team scores.
