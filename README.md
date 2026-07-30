# LoRA Fine-Tuning of FLAN-T5 for Financial Intent Classification

Fine-tunes `google/flan-t5-small` using LoRA (PEFT) on the **Banking77** dataset
(77 fine-grained customer-intent classes from the banking/fintech domain — e.g.
"card_not_working", "fraudulent_transaction", "declined_transfer") and evaluates
zero-shot vs. fine-tuned performance.

This is deliberately scoped to be runnable on a free Colab/Kaggle GPU in under
an hour of training.

## Why this project
- Uses an **open-weight LLM** (Flan-T5) rather than a hosted API — directly
  demonstrates hands-on training/fine-tuning, not just prompting.
- Uses **PEFT/LoRA**, not full fine-tuning — realistic, resource-efficient, and
  matches what's actually used in production.
- Domain (banking/fraud/customer-intent) is adjacent to identity verification
  and financial-risk reasoning.
- Produces a **documented before/after evaluation**, not just a training run.

## Setup (run on Google Colab or Kaggle, GPU runtime)

```bash
pip install -r requirements.txt
```

## How to run

```bash
# 1. Baseline (zero-shot) evaluation — establishes the "before" number
python train.py --eval_only_baseline

# 2. Fine-tune with LoRA
python train.py

# 3. Full evaluation (accuracy, F1, confusion analysis) on the fine-tuned model
python eval.py

# 4. Robustness evaluation — test against noisy/perturbed inputs
python robustness_eval.py
```

Each script writes its results to `results/` as JSON + a short markdown report.

## What to report on your resume / in your writeup

After running, fill in `results/summary.md` (auto-generated) with the real
numbers, and use that to write 2-3 resume bullets. Do NOT hand-write numbers
without running the code — the whole point of this project is that the
evaluation is real and you can defend it in an interview.

## Files
- `train.py` — loads Banking77, sets up LoRA config, fine-tunes, saves adapter weights
- `eval.py` — full test-set evaluation: accuracy, macro-F1, top confused class pairs
- `robustness_eval.py` — re-evaluates the fine-tuned model against typo/case/noise perturbations of the test inputs
- `requirements.txt` — pinned dependencies
