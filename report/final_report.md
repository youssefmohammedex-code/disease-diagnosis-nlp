# Disease diagnosis from symptom descriptions

## Abstract

We compared models that assign a written symptom description to one of 24 dataset labels. The study uses Symptom2Disease and a shared stratified split to compare a TF-IDF baseline, a categorical hidden Markov model (HMM), recurrent neural networks and a Transformer. On the verified holdout of 231 descriptions, TF-IDF with logistic regression scored 95.67% accuracy and 95.68% macro F1. The HMM achieved 93.51% accuracy and 93.65% macro F1. The selected transformer, DistilBERT, achieved 75.76% accuracy and 72.74% macro F1.

## Introduction

The classifier receives one symptom description and returns one of the labels in the dataset. We compare methods that model vocabulary directly, model word sequences, or use pretrained language representations. This benchmark measures classification on the course dataset. The project is for educational use only.

## Dataset and preprocessing

The public Symptom2Disease copy used for the local run contained 1,200 rows. After trimming text and labels, the audit found 47 repeated descriptions, zero empty rows and zero descriptions repeated with conflicting labels. The 1,153 unique descriptions covered 24 disease labels with 38–50 examples per label. The stratified 80/20 split (seed 42) contained 922 training and 231 held-out descriptions. We reserved 139 of the training descriptions for validation when selecting hyperparameters. [Dataset](https://www.kaggle.com/datasets/niyarrbarman/symptom2disease) · [CSV mirror used for this run](https://github.com/SayamAlt/Symptoms-Disease-Text-Classification)

The processed files preserve the original description for Transformers. For the baseline, HMM and recurrent models, cleaning lowercases the text, removes punctuation and digits, filters stopwords, and keeps negations such as “no” and “not.” The training median fell from 30 to 16 words, and the 95th percentile fell from 43 to 22. Word frequencies and length statistics use training descriptions. The dataset audit and class counts cover the full dataset.

![Unique and training examples per disease](figures/class_counts.png)

![Raw and cleaned text length distributions](figures/text_lengths.png)

We tested WordNet lemmatization with the same TF-IDF pipeline and the same validation rows. Both preprocessing variants reached 98.56% validation accuracy and 98.61% macro F1. We kept the established cleaning for the reproduced comparison. The exploratory workflow also generates top-word counts and word clouds per disease. [NLTK WordNet lemmatizer](https://www.nltk.org/api/nltk.stem.wordnet.html)

## Models

### TF-IDF and logistic regression

The baseline represents each cleaned description by TF-IDF scores for individual words and adjacent word pairs. TF-IDF gives more weight to terms that occur in fewer training descriptions. Logistic regression learns a class score from those features and predicts the label with the highest score. We fit the vocabulary and classifier on the full training file.

### Categorical hidden Markov model

Each disease has a separate HMM that models the sequence of observed word IDs. A start distribution gives the probability of each first hidden state. The transition matrix gives the probability of moving between states. The emission matrix gives the probability of each word ID in a state. The states are learned from text and carry no assigned clinical meaning.

The models share a training vocabulary and an unknown-word ID. Each description starts a separate sequence when fitting. Positive pseudocounts smooth the probabilities of unseen tokens and transitions. For classification, each model computes the log-likelihood of the same observation sequence by summing over possible hidden-state paths. The classifier returns the disease whose model assigns the highest log-likelihood.

We compared 2–8 hidden states using validation macro F1. Six states performed best at 98.60% validation macro F1 and 98.56% accuracy. We refit with six states using all 922 training rows before scoring the holdout. Individual classes have few examples relative to the vocabulary and parameter count. The fitting library reported sparse-data and convergence warnings for some class fits, so the result describes this split and configuration. [Rabiner's HMM tutorial](https://doi.org/10.1109/5.18626) · [hmmlearn categorical HMM](https://hmmlearn.readthedocs.io/en/stable/api.html#hmmlearn.hmm.CategoricalHMM)

### Recurrent models

Plain RNN, LSTM, BiLSTM and GRU share a trainable embedding, a packed recurrent layer, dropout and a linear prediction head. Packing excludes padding positions. The LSTM uses gates to retain and update a memory state, and the bidirectional variant combines final states from both directions. The GRU uses reset and update gates to control its hidden state. We compared random and pretrained 100-dimensional GloVe initializations for LSTM under a matched reference configuration. Each variant used validation macro F1 for checkpoint selection. [Recurrent model experiments](rnn.md)

### Transformer and demo

Member C's workflow fine-tunes DistilBERT and Bio_ClinicalBERT on original text using a stratified validation slice. The workflow selects a checkpoint by validation macro F1 and breaks ties by accuracy. The Gradio demo presents the three highest-scoring dataset labels. The backup recording uses TF-IDF with logistic regression, the strongest model in the team's held-out comparison. The separate robustness protocol measures top-1 and top-3 accuracy on team-written examples with short phrases and typos. DistilBERT was selected by validation macro F1 and achieved 72.74% macro F1 on the holdout. DistilBERT's performance on 30 AI-drafted prompts was 12/30 (40.0%) top-1 and 18/30 (60.0%) top-3 accuracy. The team-authored examples remain pending. [Transformer and demo report](transformer.md)

## Evaluation and results

The shared evaluator computes accuracy, macro precision, macro recall and macro F1. The macro metrics give equal weight to the 24 labels. It also saves per-class metrics and labeled confusion matrices. The local files used for the Member A models matched the files used for the existing Member B scores byte for byte.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| TF-IDF + logistic regression | 95.67% | 96.09% | 95.83% | 95.68% |
| BiLSTM | 93.51% | 94.31% | 93.75% | 93.72% |
| LSTM (GloVe) | 93.51% | 94.36% | 93.70% | 93.71% |
| Categorical HMM | 93.51% | 94.36% | 93.75% | 93.65% |
| LSTM (random) | 90.91% | 91.28% | 91.25% | 90.90% |
| GRU | 85.28% | 86.65% | 85.83% | 85.63% |
| Plain RNN | 68.40% | 73.16% | 69.34% | 68.59% |
| DistilBERT | 75.76% | 74.63% | 76.57% | 72.74% |

![Held-out accuracy and macro F1 on the verified split](figures/model_comparison.png)

### Error analysis

The baseline made 10 errors on the holdout. Its most frequent directional error was predicting Typhoid for 3 of 10 Dengue descriptions. The training descriptions for those labels shared terms such as “fever,” “headache,” and “vomiting.” The baseline also predicted Chicken pox for one Dengue description. The associated training groups both used “fever” and “red spots.” These overlaps are plausible explanations from the dataset text.

The HMM predicted Typhoid for two Dengue descriptions and gastroesophageal reflux disease for two peptic ulcer disease descriptions. Their corresponding training groups share words such as “eating” and “food.” The HMM's 15 errors and the baseline's 10 errors illustrate why inspecting confusion pairs adds detail beyond the aggregate scores.

## Conclusion

The highest held-out macro F1 was 95.68% from TF-IDF + logistic regression on the verified split. The HMM was within 2.03 percentage points of its macro F1, and BiLSTM and GloVe LSTM performed similarly to the HMM. The sample is small, with 8–10 held-out descriptions per label. The transformer comparison used the same frozen holdout as the classical and recurrent models.

[References](references.md) · [Reproduction and scoring commands](../docs/member-a.md)
