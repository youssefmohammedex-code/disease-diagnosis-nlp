# Transformer and demo

This model classifies free-text descriptions into the project's 24 disease labels. It is an educational course project and must never guide healthcare decisions.

## Train on the shared split

Run these commands from the repository root. A Colab or Kaggle GPU is suitable for training. The demo can run on a CPU. Use the project's requirements and PyTorch 2.6 or later because the original Bio_ClinicalBERT checkpoint is distributed as a PyTorch binary.

1. Place the team's agreed `train.csv`, `test.csv` and `labels.json` in `data/processed/`. Use the shared files for official results.
2. Fine-tune both candidates on the same subset of the raw training text. The script reserves 15% of the training file for stratified validation and selects the winner by validation macro F1, with validation accuracy as the tie-breaker.

   ```sh
   python src/train_transformer.py
   ```

   To try only DistilBERT first, use `--models DistilBERT --output-dir models/distilbert-trial`. A smaller `--batch-size` reduces memory use. Training saves the winning model, tokenizer, embedded label mapping and validation summary in `models/transformer/`. Choose a fresh `--output-dir` for later trials.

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

Open the local Gradio URL and enter a fictional symptom description. The demo returns up to three dataset labels ranked by their softmax scores. It can load the saved checkpoint without downloading anything or reading the dataset. Add `--model-dir` to either command when using a checkpoint saved in another directory.

After the final checkpoint is available, record a short backup video showing one fictional input, the three ranked labels, and the educational disclaimer.

## Presentation notes

| Slide | Content |
|---|---|
| 1 | Project title and team |
| 2 | Task and example input format |
| 3 | Dataset and shared split |
| 4 | TF-IDF baseline |
| 5 | LSTM, BiLSTM and GRU comparison |
| 6 | DistilBERT versus Bio_ClinicalBERT and how the winner is selected |
| 7 | Held-out model comparison, using the shared evaluation results |
| 8 | Confusion matrix and examples of common errors |
| 9 | Robustness set and top-1/top-3 accuracy |
| 10 | Gradio walkthrough with a fictional example |
| 11 | Limitations and educational-use disclaimer |
| 12 | Conclusions and references |

For slide 6, explain that both checkpoints see the same raw text and validation examples. For slides 9 and 10, distinguish the fraction of correct predictions in a labeled group from the individual score displayed by the demo. Insert the measured results and coordinate with the baseline and RNN owners before assembling the presentation.
