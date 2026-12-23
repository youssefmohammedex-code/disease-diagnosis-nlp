# Disease Diagnosis from Symptoms (NLP Project)

The model reads a patient's free-text description of symptoms and classifies it into one of **24 diseases**.
We compare a TF-IDF baseline, a Hidden Markov Model (HMM), recurrent models (plain RNN / LSTM / BiLSTM / GRU) and a fine-tuned transformer (DistilBERT / Bio_ClinicalBERT).

## Required techniques

The TA asked every project to apply **all five** of these. Each one has an owner:

| Technique | How we use it | Owner | Script |
|---|---|---|---|
| **HMM** | One `CategoricalHMM` per disease, trained on that disease's word sequences. A sentence gets the disease whose HMM gives it the highest log-likelihood | Member A | `src/train_hmm.py` |
| **RNN** | Plain `nn.RNN` classifier, the same model class as the LSTM/GRU with the cell type as a setting | Member B | `src/train_rnn.py` |
| **LSTM** | LSTM and Bidirectional LSTM, with random vs. GloVe embeddings | Member B | `src/train_rnn.py` |
| **GRU** | GRU classifier, compared with the LSTM on speed and accuracy | Member B | `src/train_rnn.py` |
| **Transformer** | Fine-tuned DistilBERT vs. Bio_ClinicalBERT, keeping the better one | Member C | `src/train_transformer.py` |

All of them use the same split and are scored by `evaluate.py`, so they land side by side in `results/results.csv`.
> **Disclaimer:** this is an educational course project. It is **not** a medical tool and must not be used for real diagnosis.

**Deadline:** 7 January 2027

**New here?** Read the [working guidelines](docs/working-guidelines.md) before you train or score a model.

## Team

| Member | Role | Owns |
|---|---|---|
| Member A | Data, evaluation & HMM | `src/preprocess.py`, `src/evaluate.py`, `src/baseline.py`, `src/train_hmm.py`, report assembly |
| Member B | Recurrent models | `src/rnn_data.py`, `src/train_rnn.py` (RNN / LSTM / BiLSTM / GRU), RNN report section, references |
| Member C | Transformer & demo | `src/train_transformer.py`, `app/app.py`, slides |

The full task plan and timeline are in [`docs/disease-diagnosis-plan.html`](docs/disease-diagnosis-plan.html).

## Dataset

We use the Symptom2Disease dataset from Kaggle: about 1,200 symptom descriptions, 24 diseases, 50 per class.
See [`data/README.md`](data/README.md) for how to download it. The raw data is **not** committed to the repo.

After removing repeated descriptions, 1,153 remain. The official split is **922 for training and 231 for testing** (stratified, seed 42). Before you train, [check that your files match it](docs/working-guidelines.md#check-your-files-first).

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline

```bash
python src/preprocess.py      # cleans data, writes data/processed/train.csv and test.csv (seed 42)
python src/eda.py             # data audit, class balance, text lengths and word clouds
python src/baseline.py        # score TF-IDF + Logistic Regression on the frozen test split
python src/train_hmm.py       # tune and save one categorical HMM per disease (Member A)
python src/train_rnn.py       # Validate plain RNN, LSTM, BiLSTM and GRU (Member B)
python src/train_transformer.py   # Compare DistilBERT and Bio_ClinicalBERT (Member C)
python app/app.py             # Gradio demo                 (Member C)
```

See the [Member A workflow](docs/member-a.md) for data checks, HMM scoring and the final comparison. The [team report](report/final_report.md) brings the results together. The [recurrent model guide](report/rnn.md) and the [transformer and demo guide](docs/transformer.md) give the model-specific commands.

Every model is scored with `src/evaluate.py`. It writes a confusion-matrix image and CSV, a per-class report CSV, and a row in `results/results.csv`.

## Tests (must pass before a PR can merge)

Every pull request into `main` runs the **PR checks / tests** GitHub Action. You can't merge until it passes.
The tests use a small synthetic dataset, so they don't need the Kaggle data. Run them locally before you push:

```bash
pip install -r requirements-ci.txt
pytest
```

What's checked:
- `preprocess.py`: text cleaning, the split is stratified, has no train/test overlap, and gives the same result every run
- `evaluate.py`: metrics are correct, the confusion matrix image and `results.csv` are written
- `baseline.py`, `train_hmm.py`, and `train_rnn.py`: run end to end on synthetic data
- Repo hygiene: no datasets, model weights or files over 5 MB are committed, and `tests/robustness_set.csv` keeps its format
- All Python files compile

When you add a model, add a test for it in `tests/` (for example, it trains for one epoch on the synthetic data without crashing).

## Team rules

1. **One split.** Nobody re-splits the data. Everyone uses `data/processed/train.csv` and `test.csv`, and [checks them](docs/working-guidelines.md#check-your-files-first) before training.
2. **One evaluation script.** Every model's final score comes from `evaluate.py`.
3. **The test set is locked.** Tune on a validation slice of `train.csv`, and run on `test.csv` once per final model.
4. **Branches.** Work on your own branch (`data`, `hmm`, `rnn`, `transformer`) and open a pull request into `main`.
5. **No plagiarism.** Write your own code and text, and cite everything in `report/references.md`.
6. **Don't commit** datasets, trained model weights or `.venv`. They are already listed in `.gitignore`.

## Repository layout

```
data/            dataset instructions (raw/processed files are git-ignored)
notebooks/       EDA and experiment notebooks
src/             preprocessing, evaluation, baseline and model training scripts
models/          saved model weights (git-ignored)
results/         metrics CSV and confusion-matrix images
app/             Gradio demo
tests/           robustness test set written by the team
report/          final report and references
docs/            project plan, working guidelines and model guides
```
