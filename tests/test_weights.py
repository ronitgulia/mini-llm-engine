from pathlib import Path

import torch

from engine.weights import load_weights

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "SmolLM2-135M"
WEIGHTS = load_weights(MODEL_DIR)


def test_tensor_count_and_total():
    assert len(WEIGHTS) == 272
    total = sum(t.numel() for t in WEIGHTS.values())
    assert total == 134_515_008


def test_embedding_table():
    table = WEIGHTS["model.embed_tokens.weight"]
    assert tuple(table.shape) == (49152, 576)
    assert table.dtype == torch.float32