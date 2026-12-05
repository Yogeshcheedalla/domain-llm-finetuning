# Domain-Specific LLM Fine-Tuning Studio (LoRA / QLoRA)

> **End-to-end SFT preparation and experimentation studio featuring instruction dataset validation, duplicate/leakage detection, pre-flight 4-bit QLoRA VRAM estimation, and SQLite loss/perplexity tracking.**

---

## Problem Statement
Fine-tuning runs frequently fail mid-epoch with CUDA OOM errors or overfit silently on duplicate/corrupted instruction rows because teams skip pre-flight dataset and VRAM validation.

---

## System Architecture
- **Validation & VRAM Engine (`app/engine.py`)**: Schema/duplicate checker (`validate_dataset`), QLoRA vs FP16 LoRA memory estimator (`estimate_qlora_vram`), and SFT loss/perplexity curve simulator (`run_sft_simulation`).
- **API & Experiment Ledger (`app/main.py`)**: FastAPI `/api/dataset/validate`, `/api/train`, `/api/runs` backed by SQLite `finetune.db`.
- **Frontend (`frontend/index.html`)**: Clean dark-mode configurator for model size, LoRA rank, and 4-bit quantization.

---

## Core Engineering Features
1. **Instruction Dataset Validator**: Checks required `instruction` and `output` fields row-by-row.
2. **Duplicate Prompt Detector**: Flags repeated prompts that cause memorization or train/eval leakage.
3. **LoRA / QLoRA Configurator**: Supports custom `params_b`, `rank`, `alpha`, `use_4bit`, and `epochs`.
4. **Loss & Perplexity Curve Tracker**: Tracks per-epoch training loss and `exp(loss)` perplexity.
5. **Persistent Experiment Ledger**: Stores all run configs and metrics in SQLite.

---

## Standout Features (Why This Outperforms Basic Fine-Tuning Scripts)
1. **Pre-Flight VRAM & Trainable Parameter Calculator (`estimate_qlora_vram`)**
   - Computes 4-bit NF4 base weight memory (`0.55 B/param`), trainable LoRA adapter percentage (`< 1%`), optimizer states, and activation buffers before allocating GPU compute.
2. **Dataset Contamination Guard (`validate_dataset`)**
   - Catches missing fields and exact duplicate instructions upfront with detailed error indices.
3. **Structured SQLite Run Comparison**
   - Logs every experiment's hyperparameters, VRAM footprint, and loss curve for reproducible model selection.

---

## API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/dataset/validate` | Validate instruction/output schema and count duplicates |
| `POST` | `/api/train` | Compute QLoRA VRAM/trainable-% and record SFT loss/perplexity curve |
| `GET` | `/api/runs` | List persisted fine-tuning runs |

---

## Quickstart & Testing
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# Open http://127.0.0.1:8000

pytest -q
```

---

## Interview Talking Points
- *"Before launching a 4-bit QLoRA run, my pre-flight calculator estimates base weights, adapter optimizer states, and activation buffers so we know if a 4B–7B model fits inside consumer VRAM."*
