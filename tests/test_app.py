import os
import tempfile
from fastapi.testclient import TestClient

os.environ["FT_DB"] = os.path.join(tempfile.gettempdir(), "test_ft.db")
from app.main import app  # noqa: E402

client = TestClient(app)


def test_dataset_validation_and_qlora_estimator():
    val = client.post("/api/dataset/validate", json={"samples": [
        {"instruction": "Explain LoRA", "output": "Low-Rank Adaptation freezes base weights."},
        {"instruction": "Explain LoRA", "output": "Duplicate prompt"},
        {"instruction": "", "output": "missing prompt"},
    ]}).json()
    assert val["valid"] == 2
    assert val["duplicates"] == 1
    assert len(val["errors"]) == 1

    run = client.post("/api/train", json={"base_model": "Qwen3-4B", "params_b": 4.0, "rank": 16, "use_4bit": True, "epochs": 3}).json()
    assert run["total_vram_gb"] < 6.0
    assert run["loss_curve"][-1]["train_loss"] < run["loss_curve"][0]["train_loss"]
