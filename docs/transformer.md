# Transformer and demo

This model classifies free-text descriptions into the project's 24 disease labels. It is an educational course project and must never guide healthcare decisions.

## Train on the shared split

Run these commands from the repository root. A Colab or Kaggle GPU is suitable for training. The demo can run on a CPU. Use the project's requirements and PyTorch 2.6 or later because the original Bio_ClinicalBERT checkpoint is distributed as a PyTorch binary.

1. Place the team's agreed `train.csv`, `test.csv` and `labels.json` in `data/processed/`. Verify them against the [official fingerprints](working-guidelines.md#check-your-files-first).
2. Fine-tune both candidates on the same subset of the raw training text. The script reserves 15% of the training file for stratified validation and selects the winner by validation macro F1, with validation accuracy as the tie-breaker.

   ```sh
   python src/train_transformer.py
   ```

   To try only DistilBERT first, use `--models DistilBERT --output-dir models/distilbert-trial`. On a CUDA GPU, add `--fp16` for mixed precision. A smaller `--batch-size` reduces memory use. Training saves the winning model, tokenizer, embedded label mapping, validation scores and selected epochs in `models/transformer/`. Choose a fresh `--output-dir` for later trials.

3. Once model selection is final, score the winner once on the official test file. The shared evaluator writes the results row and confusion matrix.

   ```sh
   python src/train_transformer.py --evaluate-test
   ```

## Robustness and live demo

Add the team's 30 independently written inputs to `tests/robustness_set.csv`. Include short descriptions and typos. Use disease names exactly as they appear in the shared labels, and record the author in `written_by`. Keep these examples separate from training and model selection.

```sh
python -m app.robustness
python app/app.py
```

For a repeatable preliminary check while the team writes its own examples, run `python -m app.robustness --csv tests/robustness_draft.csv`. The draft CSV identifies its 30 AI-assisted examples explicitly, and covers all 24 dataset labels.

Open the local Gradio URL and enter a fictional symptom description. The demo returns up to three dataset labels ranked by their softmax scores. It can load the saved checkpoint without downloading anything or reading the dataset. With a transformer checkpoint in another directory, pass `--model-dir` to the demo or scorer. Run `python app/app.py --tfidf` to serve the team's TF-IDF baseline from the verified training split.

The [backup recording](../report/backup-demo.webm) shows a fictional input, the three ranked labels and the educational disclaimer.

## Presentation notes

The [editable deck](../report/disease-diagnosis-presentation.pptx) uses the benchmark results and covers all five required techniques.

| Slide | Content |
|---|---|
| 1 | Project title and team |
| 2 | Task and example input format |
| 3 | Dataset and shared split |
| 4 | TF-IDF baseline |
| 5 | Categorical HMM |
| 6 | Plain RNN, LSTM, BiLSTM and GRU comparison |
| 7 | DistilBERT versus Bio_ClinicalBERT and how the winner is selected |
| 8 | Held-out model comparison, using the shared evaluation results |
| 9 | Confusion matrix and examples of common errors |
| 10 | Robustness set and top-1/top-3 accuracy |
| 11 | Gradio walkthrough with a fictional example |
| 12 | Conclusions, limitations and references |

For slide 7, explain that both checkpoints see the same raw text and validation examples. For slides 10 and 11, distinguish the fraction of correct predictions in a labeled group from the individual score displayed by the demo.
