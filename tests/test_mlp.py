import torch

from engine.mlp import mlp_layer, silu


def test_silu_values():
    x = torch.tensor([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0])
    expected = torch.tensor([-0.0719, -0.2384, -0.2689, 0.0, 0.7311, 1.7616, 3.9281])
    assert torch.allclose(silu(x), expected, atol=1e-4)


def test_mlp_hand_example():
    # one token with 2 numbers, a "room" that widens 2 -> 3 and squeezes back 3 -> 2
    x = torch.tensor([[[1.0, 2.0]]])
    gate_w = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    up_w = torch.tensor([[1.0, 1.0], [1.0, -1.0], [0.0, 2.0]])
    down_w = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    out = mlp_layer(x, gate_w, up_w, down_w)
    # gate = [1, 2, 3] -> silu = [0.7311, 1.7616, 2.8577]
    # up = [3, -1, 4]
    # product = [2.1932, -1.7616, 11.4309] -> down -> [2.1932, 9.6693]
    assert torch.allclose(out, torch.tensor([[[2.1932, 9.6693]]]), atol=1e-3)


def test_tokens_do_not_talk_to_each_other():
    torch.manual_seed(0)
    gate_w = torch.randn(12, 4)
    up_w = torch.randn(12, 4)
    down_w = torch.randn(4, 12)
    x = torch.randn(1, 5, 4)
    before = mlp_layer(x, gate_w, up_w, down_w)

    x2 = x.clone()
    x2[:, 2] = torch.randn(1, 4)  # change only token 2
    after = mlp_layer(x2, gate_w, up_w, down_w)

    assert torch.allclose(before[:, [0, 1, 3, 4]], after[:, [0, 1, 3, 4]])  # others unchanged
    assert not torch.allclose(before[:, 2], after[:, 2])                    # token 2 changed


def test_mlp_layer_matches_official(weights, reference):
    torch.manual_seed(0)
    x = torch.randn(2, 7, 576)  # 2 texts, 7 tokens, 576 numbers each

    with torch.no_grad():
        expected = reference.model.layers[0].mlp(x)

    prefix = "model.layers.0.mlp."
    ours = mlp_layer(
        x,
        weights[prefix + "gate_proj.weight"],
        weights[prefix + "up_proj.weight"],
        weights[prefix + "down_proj.weight"],
    )

    assert ours.shape == expected.shape == (2, 7, 576)
    assert torch.allclose(ours, expected, atol=1e-4)