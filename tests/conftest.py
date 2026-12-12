import json
from pathlib import Path

import pytest
from transformers import AutoModelForCausalLM

from engine.weights import load_weights

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "SmolLM2-135M"


@pytest.fixture(scope="session")
def config():
    """The raw config.json as a Python dictionary."""
    return json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def weights():
    """Our own loader: {tensor name: float32 tensor}."""
    return load_weights(MODEL_DIR)


@pytest.fixture(scope="session")
def reference():
    """The official Hugging Face model, our answer key."""
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR))
    model = model.float()
    model.eval()
    return model