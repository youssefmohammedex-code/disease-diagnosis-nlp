"""Run a local Gradio demo for the saved symptom classifier."""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "transformer"
DISCLAIMER = (
    "Educational course project only. This is not a medical tool. "
    "Scores describe the model's predictions and should not guide healthcare decisions."
)


class SymptomClassifier:
    def __init__(self, model_dir):
        if not (model_dir / "config.json").is_file():
            raise FileNotFoundError(f"Missing checkpoint at {model_dir}. Train a transformer first.")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def top_three(self, texts):
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(self.device)
        scores = self.model(**inputs).logits.softmax(dim=-1)
        probabilities, label_ids = scores.topk(min(3, self.model.config.num_labels), dim=-1)
        return [
            {
                self.model.config.id2label[label_id]: probability
                for label_id, probability in zip(ids, values)
            }
            for ids, values in zip(label_ids.tolist(), probabilities.tolist())
        ]


class TfidfClassifier:
    """Serve the team's existing baseline using the official training split."""

    def __init__(self):
        sys.path.insert(0, str(ROOT / "src"))
        from baseline import build_model
        from preprocess import clean
        from rnn_data import DATA, read_split

        train = read_split(DATA, "train.csv")
        self.classifier = build_model().fit(train["clean_text"], train["label"])
        self.labels = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
        self.clean = clean

    def top_three(self, texts):
        probabilities = self.classifier.predict_proba([self.clean(text) for text in texts])
        return [
            {
                self.labels[str(label)]: float(score)
                for label, score in sorted(
                    zip(self.classifier.classes_, scores), key=lambda pair: pair[1], reverse=True
                )[:3]
            }
            for scores in probabilities
        ]


def build_demo(classifier):
    import gradio as gr

    def predict(text):
        if not text or not text.strip():
            raise gr.Error("Enter an example symptom description.")
        return classifier.top_three([text.strip()])[0]

    return gr.Interface(
        fn=predict,
        inputs=gr.Textbox(lines=4, label="Example symptom description"),
        outputs=gr.Label(num_top_classes=3, label="Top 3 model predictions"),
        title="Symptom classifier demo",
        description=(
            "Showing scores from the TF-IDF and logistic regression baseline. " + DISCLAIMER
            if isinstance(classifier, TfidfClassifier) else DISCLAIMER
        ),
        flagging_mode="never",
        analytics_enabled=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    model.add_argument("--tfidf", action="store_true", help="serve the shared TF-IDF baseline")
    args = parser.parse_args()
    try:
        classifier = TfidfClassifier() if args.tfidf else SymptomClassifier(args.model_dir)
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\n")
    build_demo(classifier).launch(share=False)


if __name__ == "__main__":
    main()
