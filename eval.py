"""
Full evaluation of the LoRA-fine-tuned model on the Banking77 test set:
accuracy, macro-F1, and the most confused class pairs.

Usage:
    python eval.py
"""

import json
import os
from collections import Counter

import torch
from datasets import load_dataset
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "google/flan-t5-small"
ADAPTER_DIR = "results/lora_adapter"
RESULTS_DIR = "results"


def load_model():
    base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return model, tokenizer, device


def run_eval(model, tokenizer, device, ds, label_names):
    predictions, references = [], []
    for ex in ds["test"]:
        prompt = f"Classify the customer support message into an intent category: {ex['text']}"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=8)
        pred = tokenizer.decode(out[0], skip_special_tokens=True).strip().lower()
        gold = label_names[ex["label"]].replace("_", " ").lower()
        predictions.append(pred)
        references.append(gold)
    return predictions, references


def top_confusions(predictions, references, top_n=10):
    confusions = Counter()
    for p, r in zip(predictions, references):
        if p != r:
            confusions[(r, p)] += 1
    return confusions.most_common(top_n)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading dataset and fine-tuned model...")
    ds = load_dataset("banking77")
    label_names = ds["train"].features["label"].names
    model, tokenizer, device = load_model()

    print(f"Running evaluation on {len(ds['test'])} test examples...")
    predictions, references = run_eval(model, tokenizer, device, ds, label_names)

    acc = accuracy_score(references, predictions)
    # Use only the labels that actually appear as references for macro-F1
    macro_f1 = f1_score(references, predictions, average="macro", zero_division=0)

    confusions = top_confusions(predictions, references)

    with open(os.path.join(RESULTS_DIR, "baseline.json")) as f:
        baseline = json.load(f)

    report = {
        "zero_shot_accuracy": baseline["accuracy"],
        "fine_tuned_accuracy": acc,
        "fine_tuned_macro_f1": macro_f1,
        "n_test_examples": len(ds["test"]),
        "top_confused_pairs": [
            {"true": t, "predicted": p, "count": c} for (t, p), c in confusions
        ],
    }

    with open(os.path.join(RESULTS_DIR, "eval_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    summary_md = f"""# Evaluation Summary

| Metric | Value |
|---|---|
| Zero-shot accuracy (before fine-tuning) | {baseline['accuracy']:.2%} |
| Fine-tuned accuracy | {acc:.2%} |
| Fine-tuned macro-F1 | {macro_f1:.4f} |
| Test set size | {len(ds['test'])} |

## Top confused class pairs (true -> predicted)
"""
    for row in report["top_confused_pairs"]:
        summary_md += f"- **{row['true']}** -> {row['predicted']} ({row['count']} times)\n"

    with open(os.path.join(RESULTS_DIR, "summary.md"), "w") as f:
        f.write(summary_md)

    print(summary_md)
    print("Full report written to results/eval_report.json and results/summary.md")


if __name__ == "__main__":
    main()
