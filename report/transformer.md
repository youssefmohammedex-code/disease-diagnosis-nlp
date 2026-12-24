# Transformer classifier and demo

We fine-tuned DistilBERT and Bio_ClinicalBERT to assign a symptom description to one of the 24 project labels. DistilBERT provides a smaller general-purpose encoder. Bio_ClinicalBERT was pretrained on clinical notes, which motivates testing whether it transfers to the dataset's patient-style descriptions. See the [references](references.md#transformer-implementation) for the checkpoints and libraries.

## Final results on the official split

The raw text and labels came from the frozen split documented in the
[working guidelines](../docs/working-guidelines.md). We checked that all three
file fingerprints matched before training. Both pretrained encoders used the
same 783 training and 139 validation rows. The run used seed 42,
three epochs, a batch size of 16, a learning rate of
0.00002 and truncation at 128 tokens.
Each checkpoint shown below was selected within its run by validation macro F1.

| Candidate | Checkpoint epoch | Validation accuracy | Validation macro F1 |
|---|---:|---:|---:|
| DistilBERT | 3 | 78.42% | 75.48% |
| Bio_ClinicalBERT | 3 | 43.88% | 36.42% |

DistilBERT used its uncased tokenizer. Bio_ClinicalBERT preserved case.

We selected **DistilBERT** using validation macro F1 and ran it once through the
shared evaluator on the 231 held-out descriptions.

| Test accuracy | Macro precision | Macro recall | Macro F1 |
|---:|---:|---:|---:|
| 75.76% | 74.63% | 76.57% | 72.74% |

The model predicted gastroesophageal reflux disease for 7 of 10 peptic ulcer disease descriptions and missed all 10 drug reaction descriptions.

[Results CSV](../results/results.csv) · [Validation scores](../results/transformer_validation.json) ·
[Per-class metrics](../results/report_distilbert.csv) · [Confusion matrix](../results/cm_distilbert.png)

## Demo and robustness

The Gradio app can load the chosen transformer and rank the top three dataset
labels by softmax score. On the 30 [AI-drafted fictional prompts](../tests/robustness_draft.csv),
top-1 accuracy was **12/30 (40.0%)** and top-3 was **18/30 (60.0%)**.
The prompts cover all 24 labels and have zero exact text matches in
Symptom2Disease. The scores describe this preliminary fixture. The
[team-authored set](../tests/robustness_set.csv) still needs independently written
examples before its score can be reported.

The classifier can only choose among the dataset labels. Its softmax scores
describe model ranking. This is an educational project and must never guide
healthcare decisions.

The [team presentation](disease-diagnosis-presentation.pptx) compares all five required techniques. The [backup demo recording](backup-demo.webm) uses the TF-IDF baseline, which led the team's held-out comparison at 95.68% macro F1.
