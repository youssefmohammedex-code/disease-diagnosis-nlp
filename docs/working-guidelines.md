# Working guidelines

Read this before you train or score a model. It fixes the data split everyone uses and lists the mistakes that would make our scores impossible to compare.

## The official data split

Every model is trained and scored on this split. Nobody makes a new one.

| | |
|---|---|
| Source | `Symptom2Disease.csv`: 1,200 rows, 24 diseases |
| After removing 47 repeated descriptions | 1,153 rows |
| `train.csv` | 922 rows, 30–40 per disease |
| `test.csv` | 231 rows, 8–10 per disease |
| How it was made | `python src/preprocess.py`: stratified 80/20 split, seed 42 |

The raw file came from a [GitHub copy](https://github.com/SayamAlt/Symptoms-Disease-Text-Classification) of the [Kaggle dataset](https://www.kaggle.com/datasets/niyarrbarman/symptom2disease). If you download it from Kaggle instead, the check below tells you whether you got the same data.

## Check your files first

Run this from the repository root before you train anything:

```sh
python -c "import hashlib, pathlib; [print(hashlib.sha256(pathlib.Path('data/processed', n).read_text(encoding='utf-8').encode()).hexdigest()[:16], n) for n in ('train.csv', 'test.csv', 'labels.json')]"
```

You should see exactly this:

```
313a48ae7ece2098 train.csv
4eeda27c7309489d test.csv
c9f411d2d5b3c0f8 labels.json
```

The result is the same on Windows, macOS and Linux. If a line is different, do not train or score yet:

1. **Check that NLTK is installed** in the environment you are using: `python -c "import nltk"`. Without it, `preprocess.py` shows no error but leaves the stopwords in. The rows are still the same, but `clean_text` is not. Run `pip install -r requirements.txt`, then `python src/preprocess.py` again.
2. **If it still differs,** ask a teammate whose files match to send you their three files, and put them in `data/processed/`. Do not commit them.

## Training and tuning

- Choose settings, epochs and the best model using a validation slice of `train.csv`, or cross-validation on it. Never use `test.csv` for this.
- Fit everything on training data only, including the vocabulary, TF-IDF and any length limit.
- Use `clean_text` for the baseline, HMM and recurrent models, and `text` for the Transformer.
- Set a seed and write it down. If you can, run several seeds and report the average and the spread.

## Using the test set

- Score each final model on `test.csv` once, after you have finished choosing it.
- Use `src/evaluate.py` for every final score, so that all models are measured the same way.
- Do not go back and tune a model because of its test score. If you have to score it again, for example after fixing a bug, say so in the report.
- Always say whether a number is a validation score or a test score.

## Known limits to mention in the report

- The test set is small. One description is worth about 0.4 percentage points of accuracy, so do not read much into small differences between models.
- No description appears in both files, but one training and one test description become identical after cleaning. We keep the split as it is, because changing it would make the existing scores out of date.

## If the split ever has to change

Agree on it as a team first. Then update the numbers and fingerprints on this page in the same pull request, and retrain and rescore every model.
