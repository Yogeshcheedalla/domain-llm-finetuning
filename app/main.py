import json
import os
import sqlite3
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Any, Dict, List

from .engine import init_db, run_sft_simulation, validate_dataset

DB_PATH = os.environ.get("FT_DB", os.path.join(os.path.dirname(os.path.dirname(__file__)), "finetune.db"))
FRONTEND_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "index.html")

app = FastAPI(title="Domain-Specific LLM Fine-Tuning Studio", version="1.0.0")
init_db(DB_PATH)


class DatasetIn(BaseModel):
    samples: List[Dict[str, Any]]


class TrainIn(BaseModel):
    base_model: str = "Qwen3-4B"
    params_b: float = 4.0
    rank: int = 16
    alpha: int = 32
    use_4bit: bool = True
    epochs: int = 3


@app.get("/")
def home():
    return FileResponse(FRONTEND_PATH)


@app.post("/api/dataset/validate")
def check_dataset(req: DatasetIn):
    return validate_dataset(req.samples)


@app.post("/api/train")
def train(req: TrainIn):
    return run_sft_simulation(DB_PATH, req.base_model, req.params_b, req.rank, req.alpha, req.use_4bit, req.epochs)


@app.get("/api/runs")
def runs():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT id, base_model, method, vram_gb, trainable_pct, loss_curve_json FROM ft_runs ORDER BY id DESC LIMIT 20").fetchall()
    return {"runs": [{"id": r[0], "base_model": r[1], "method": r[2], "vram_gb": r[3], "trainable_pct": r[4], "loss_curve": json.loads(r[5])} for r in rows]}
