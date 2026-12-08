"""Gradio demo: type symptoms -> top-3 likely diseases with confidence.

Owner: Member C.   Run: python app/app.py   (needs a trained model in models/transformer/)
"""
DISCLAIMER = ("Educational course project only. This is NOT a medical tool. "
              "See a doctor for any health concern.")

# TODO (Member C):
#   - load the tokenizer + model from models/transformer/ and the names from data/processed/labels.json
#   - predict(text) -> {disease: probability} for the top 3
#   - gr.Interface(fn=predict, inputs=gr.Textbox(lines=4), outputs=gr.Label(num_top_classes=3),
#                  description=DISCLAIMER).launch()

if __name__ == "__main__":
    raise NotImplementedError("Demo not written yet")
