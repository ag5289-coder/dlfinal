"""Score typed lines with the fine-tuned DistilBERT, on your own computer (CPU is fine).

Needs the folder made by the export cell in finetune_transformer.ipynb
(humor_distilbert.zip, unzipped to a folder named humor_distilbert).

    pip install torch transformers
    python code/demo_local.py humor_distilbert

The score is the model's probability that the text belongs to the dataset's
"humorous" class. It is not a measure of how funny the text is.
"""
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LEN = 64  # same truncation as training


def load(path):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    return tok, model


def humor_probability(tok, model, text):
    enc = tok(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits[0]
    return torch.softmax(logits, dim=-1)[1].item()  # label 1 = humor


def bar(p, width=20):
    k = round(p * width)
    return "#" * k + "." * (width - k)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "humor_distilbert"
    tok, model = load(path)
    print("Type a line and press Enter. Empty line to stop. Keep it clean.")
    print('Score = probability of the "humorous" class (above 0.5 = humor), not how funny it is.\n')
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            break
        p = humor_probability(tok, model, line)
        print(f"  {p:.2f} {bar(p)}  {'humor' if p > 0.5 else 'not humor'}\n")


if __name__ == "__main__":
    main()
