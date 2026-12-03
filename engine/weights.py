from pathlib import Path

from safetensors.torch import load_file


def load_weights(model_dir):
    """Read model.safetensors and return {tensor name: float32 tensor}."""
    path = Path(model_dir) / "model.safetensors"
    raw = load_file(str(path))
    return {name: tensor.float() for name, tensor in raw.items()}