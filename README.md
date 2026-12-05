# Domain-Specific LLM Fine-Tuning Studio

SFT dataset validator, LoRA/QLoRA VRAM & parameter estimator, and training run tracker with SQLite persistence.

## Core Features
1. JSONL instruction dataset validator & schema checks
2. Duplicate & prompt-leakage detector
3. 4-bit QLoRA vs FP16 LoRA memory & trainable parameter calculator
4. Epoch loss & perplexity curve tracker
5. SQLite run ledger & interactive dark-mode UI

## Standout Features (Interviewer Differentiators)
1. **Pre-Flight VRAM Calculator**: Estimates base weights, adapter states, and activation buffers before launching GPU runs.
2. **Dataset Contamination Guard**: Catches duplicate instructions before training.
3. **Persistent Experiment Ledger**: Stores hyperparameters and loss curves in SQLite.

## Quickstart
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
pytest -q
```
