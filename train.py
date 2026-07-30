"""
Fine-tune google/flan-t5-small with LoRA on the Banking77 intent classification
dataset. Also supports running a zero-shot baseline eval for comparison.

Usage:
    python train.py --eval_only_baseline   # just measure zero-shot accuracy
    python train.py                        # fine-tune with LoRA, then evaluate
"""

import argparse
import json
import os
import random

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

MODEL_NAME = "google/flan-t5-small"
RESULTS_DIR = "results"
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def format_example(example, label_names):
    label_text = label_names[example["label"]].replace("_", " ")
    prompt = f"Classify the customer support message into an intent category: {example['text']}"
    return {"input_text": prompt, "target_text": label_text}


def load_and_format_dataset():
    ds = load_dataset("banking77")
    label_names = ds["train"].features["label"].names
    ds = ds.map(lambda ex: format_example(ex, label_names))
    return ds, label_names


def tokenize_dataset(ds, tokenizer, max_input_len=64, max_target_len=8):
    def _tok(batch):
        model_inputs = tokenizer(
            batch["input_text"], max_length=max_input_len, truncation=True
        )
        labels = tokenizer(
            batch["target_text"], max_length=max_target_len, truncation=True
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return ds.map(_tok, batched=True, remove_columns=ds["train"].column_names)


def zero_shot_baseline(model, tokenizer, ds, label_names, n_samples=500):
    """Evaluate the un-fine-tuned model's zero-shot accuracy on a subset of test data."""
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    test_subset = ds["test"].shuffle(seed=SEED).select(range(min(n_samples, len(ds["test"]))))
    correct = 0
    predictions, references = [], []

    for ex in test_subset:
        inputs = tokenizer(ex["input_text"], return_tensors="pt", truncation=True, max_length=64).to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=8)
        pred = tokenizer.decode(out[0], skip_special_tokens=True).strip().lower()
        gold = ex["target_text"].strip().lower()
        predictions.append(pred)
        references.append(gold)
        if pred == gold:
            correct += 1

    accuracy = correct / len(test_subset)
    return {"accuracy": accuracy, "n_samples": len(test_subset), "predictions": predictions, "references": references}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_only_baseline", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading dataset...")
    ds, label_names = load_and_format_dataset()

    print(f"Loading tokenizer/model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    if args.eval_only_baseline:
        print("Running zero-shot baseline evaluation...")
        baseline = zero_shot_baseline(model, tokenizer, ds, label_names)
        print(f"Zero-shot accuracy: {baseline['accuracy']:.4f} (n={baseline['n_samples']})")
        with open(os.path.join(RESULTS_DIR, "baseline.json"), "w") as f:
            json.dump({"accuracy": baseline["accuracy"], "n_samples": baseline["n_samples"]}, f, indent=2)
        return

    # ---- LoRA setup ----
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=8,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q", "v"],  # standard for T5 attention
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    tokenized = tokenize_dataset(ds, tokenizer)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    training_args = Seq2SeqTrainingArguments(
        output_dir="checkpoints",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=SEED,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    print("Starting LoRA fine-tuning...")
    trainer.train()

    print("Saving LoRA adapter weights...")
    model.save_pretrained(os.path.join(RESULTS_DIR, "lora_adapter"))
    tokenizer.save_pretrained(os.path.join(RESULTS_DIR, "lora_adapter"))

    print("Done. Run eval.py next for full test-set metrics (accuracy, F1, confusion analysis).")


if __name__ == "__main__":
    main()
