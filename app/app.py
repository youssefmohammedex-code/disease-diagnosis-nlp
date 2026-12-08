"""Run a local Gradio demo for the saved symptom classifier."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "transformer"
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
        description=DISCLAIMER,
        analytics_enabled=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    try:
        classifier = SymptomClassifier(args.model_dir)
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\n")
    build_demo(classifier).launch(share=False)


if __name__ == "__main__":
    main()
