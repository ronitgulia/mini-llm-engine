import torch

from engine.layers import rms_norm


def test_rms_norm_tiny_example():
    x = torch.tensor([[3.0, 4.0]])
    w = torch.ones(2)
    out = rms_norm(x, w, eps=0.0)
    # mean of squares = (9 + 16) / 2 = 12.5, divide by sqrt(12.5) = 3.5355
    assert torch.allclose(out, torch.tensor([[0.8485, 1.1314]]), atol=1e-4)
    # the typical size of the result is now 1
    assert torch.allclose(out.pow(2).mean(), torch.tensor(1.0))


def test_rms_norm_matches_official(weights, reference):
    torch.manual_seed(0)
    x = torch.randn(2, 7, 576)  # 2 texts, 7 tokens each, 576 numbers per token

    official = reference.model.layers[0].input_layernorm
    with torch.no_grad():
        expected = official(x)

    ours = rms_norm(
        x,
        weights["model.layers.0.input_layernorm.weight"],
        eps=reference.config.rms_norm_eps,
    )

    assert ours.shape == expected.shape
    assert torch.allclose(ours, expected, atol=1e-5)