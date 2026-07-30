"""
Robustness evaluation: re-tests the fine-tuned model on the Banking77 test set
after applying simple, realistic input perturbations (typos, case noise,
character-level noise). This is the "evaluation harness beyond clean
validation data" piece the JD explicitly asks for.

Usage:
    python robustness_eval.py
"""

import json
import os
import random

import torch
from datasets import load_dataset
from peft import PeftModel
from sklearn.metrics import accuracy_score
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "google/flan-t5-small"
ADAPTER_DIR = "results/lora_adapter"
RESULTS_DIR = "results"
SEED = 42
random.seed(SEED)

KEYBOARD_NEIGHBORS = {
    "a": "sq", "b": "vn", "c": "xv", "d": "sf", "e": "wr", "f": "dg",
    "g": "fh", "h": "gj", "i": "uo", "j": "hk", "k": "jl", "l": "k",
    "m": "n", "n": "bm", "o": "ip", "p": "o", "q": "wa", "r": "et",
    "s": "ad", "t": "ry", "u": "yi", "v": "cb", "w": "qe", "x": "zc",
    "y": "tu", "z": "x",
}


def inject_typo(text, prob=0.1):
    chars = list(text)
    for i, c in enumerate(chars):
        if c.lower() in KEYBOARD_NEIGHBORS and random.random() < prob:
            chars[i] = random.choice(KEYBOARD_NEIGHBORS[c.lower()])
    return "".join(chars)


def random_case(text, prob=0.3):
    return "".join(c.upper() if random.random() < prob else c for c in text)


def drop_chars(text, prob=0.05):
    return "".join(c for c in text if random.random() > prob)


PERTURBATIONS = {
    "clean": lambda t: t,
    "typo": inject_typo,
    "random_case": random_case,
    "char_dropout": drop_chars,
}


def load_model():
    base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return model, tokenizer, device


def evaluate_condition(model, tokenizer, device, ds, label_names, perturb_fn, n_samples=300):
    subset = ds["test"].shuffle(seed=SEED).select(range(min(n_samples, len(ds["test"]))))
    predictions, references = [], []
    for ex in subset:
        noisy_text = perturb_fn(ex["text"])
        prompt = f"Classify the customer support message into an intent category: {noisy_text}"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=8)
        pred = tokenizer.decode(out[0], skip_special_tokens=True).strip().lower()
        gold = label_names[ex["label"]].replace("_", " ").lower()
        predictions.append(pred)
        references.append(gold)
    return accuracy_score(references, predictions)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Loading dataset and fine-tuned model...")
    ds = load_dataset("banking77")
    label_names = ds["train"].features["label"].names
    model, tokenizer, device = load_model()

    results = {}
    for name, fn in PERTURBATIONS.items():
        print(f"Evaluating condition: {name}")
        acc = evaluate_condition(model, tokenizer, device, ds, label_names, fn)
        results[name] = acc
        print(f"  accuracy: {acc:.2%}")

    with open(os.path.join(RESULTS_DIR, "robustness_report.json"), "w") as f:
        json.dump(results, f, indent=2)

    clean_acc = results["clean"]
    md = "# Robustness Evaluation\n\n| Perturbation | Accuracy | Delta vs Clean |\n|---|---|---|\n"
    for name, acc in results.items():
        delta = acc - clean_acc
        md += f"| {name} | {acc:.2%} | {delta:+.2%} |\n"

    with open(os.path.join(RESULTS_DIR, "robustness_summary.md"), "w") as f:
        f.write(md)

    print(md)
    print("Full report written to results/robustness_report.json and results/robustness_summary.md")


if __name__ == "__main__":
    main()
