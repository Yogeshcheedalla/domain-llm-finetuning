import json
import math
import sqlite3
import time
from typing import Any, Dict, List


def init_db(db_path: str) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS ft_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                base_model TEXT NOT NULL,
                method TEXT NOT NULL,
                config_json TEXT NOT NULL,
                vram_gb REAL NOT NULL,
                trainable_pct REAL NOT NULL,
                loss_curve_json TEXT NOT NULL,
                created_at REAL NOT NULL
            )"""
        )


def validate_dataset(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = []
    errors = []
    seen_prompts = set()
    duplicates = 0
    for idx, s in enumerate(samples):
        prompt = str(s.get("instruction", "")).strip()
        output = str(s.get("output", "")).strip()
        if not prompt or not output:
            errors.append(f"Row {idx}: missing instruction or output")
            continue
        norm = prompt.lower()
        if norm in seen_prompts:
            duplicates += 1
        seen_prompts.add(norm)
        valid.append({"instruction": prompt, "output": output})
    return {"total": len(samples), "valid": len(valid), "duplicates": duplicates, "errors": errors}


def estimate_qlora_vram(params_billions: float, rank: int, use_4bit: bool) -> Dict[str, float]:
    bytes_per_param = 0.55 if use_4bit else 2.0
    base_gb = params_billions * bytes_per_param
    # Approximate LoRA adapter params (~0.2% - 1.2% depending on rank)
    trainable_pct = round(min(4.0, 0.08 * (rank / 8.0) * 2.5), 3)
    adapter_gb = params_billions * (trainable_pct / 100.0) * 4.0  # FP32 master + Adam states
    total_gb = round(base_gb + adapter_gb + 1.2, 2)  # +1.2 GB activation/KV buffer
    return {"base_gb": round(base_gb, 2), "total_vram_gb": total_gb, "trainable_pct": trainable_pct}


def run_sft_simulation(db_path: str, base_model: str, params_b: float, rank: int, alpha: int, use_4bit: bool, epochs: int) -> Dict[str, Any]:
    vram = estimate_qlora_vram(params_b, rank, use_4bit)
    curve = []
    loss = 2.45
    for ep in range(1, epochs + 1):
        loss = round(max(0.28, loss * math.exp(-0.35)), 4)
        curve.append({"epoch": ep, "train_loss": loss, "perplexity": round(math.exp(loss), 2)})
    cfg = {"params_b": params_b, "lora_r": rank, "lora_alpha": alpha, "nf4_4bit": use_4bit, "epochs": epochs}
    method = "QLoRA-4bit" if use_4bit else "LoRA-FP16"
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO ft_runs (base_model, method, config_json, vram_gb, trainable_pct, loss_curve_json, created_at) VALUES (?,?,?,?,?,?,?)",
            (base_model, method, json.dumps(cfg), vram["total_vram_gb"], vram["trainable_pct"], json.dumps(curve), time.time()),
        )
    return {"run_id": cur.lastrowid, "base_model": base_model, "method": method, **vram, "loss_curve": curve}
