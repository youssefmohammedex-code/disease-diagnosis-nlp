# Transformer classifier and demo

We fine-tune DistilBERT and Bio_ClinicalBERT to assign a symptom description to one of the 24 project labels. DistilBERT provides a smaller general-purpose encoder. Bio_ClinicalBERT was pretrained on clinical notes, which motivates testing whether it transfers to the dataset's patient-style descriptions. See the [references](references.md#transformer-implementation) for the checkpoints and libraries.

Both models use the original text and their own tokenizers. The default run truncates inputs to 128 tokens and dynamically pads each batch. It uses a stratified 15% validation slice of the shared training file, seed 42, up to three epochs, a batch size of 16 and a learning rate of 2 × 10⁻⁵. Macro F1 gives each label equal weight in checkpoint selection. If the two candidates have the same validation macro F1, validation accuracy breaks the tie. The shared test file is reserved for the final run through the team's evaluator.

The Gradio interface uses the selected checkpoint to show the top three labels by softmax score. For robustness, we report top-1 and top-3 accuracy on a separate set of hand-written examples containing short phrases and spelling mistakes. Top-3 accuracy counts an example as correct when its expected label appears anywhere among the three predictions.

| Metric | Result |
|---|---|
| DistilBERT validation macro F1 | Pending shared training split |
| Bio_ClinicalBERT validation macro F1 | Pending shared training split |
| Winner's test accuracy and macro F1 | Pending model selection and shared test run |
| Robustness top-1 and top-3 accuracy | Pending team-written examples and trained checkpoint |

The classifier can only choose among the labels represented in the dataset. Its scores reflect model outputs and have not been calibrated for clinical use. This is an educational project. It must not be used for real diagnosis.
