import torch

from engine.attention import causal_attention


def test_story_example():
    # three tokens, head_dim = 1 (so no scaling). The last token's scores are 2, 1, 0.
    q = torch.tensor([[[[0.0], [0.0], [1.0]]]])
    k = torch.tensor([[[[2.0], [1.0], [0.0]]]])
    v = torch.tensor([[[[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]]]])
    out = causal_attention(q, k, v)
    # softmax(2, 1, 0) = 66.5%, 24.5%, 9.0%  ->  [7.10, 2.90]
    assert torch.allclose(out[0, 0, 2], torch.tensor([7.102, 2.897]), atol=1e-2)


def test_equal_scores_give_a_running_average():
    q = torch.zeros(1, 1, 3, 2)  # all-zero questions: every score is 0
    k = torch.randn(1, 1, 3, 2)
    v = torch.tensor([[[[3.0, 0.0], [0.0, 6.0], [3.0, 3.0]]]])
    out = causal_attention(q, k, v)
    # token 0 sees only itself, token 1 averages two, token 2 averages three
    expected = torch.tensor([[[[3.0, 0.0], [1.5, 3.0], [2.0, 3.0]]]])
    assert torch.allclose(out, expected, atol=1e-6)


def test_future_tokens_cannot_change_the_past():
    torch.manual_seed(0)
    q = torch.randn(1, 2, 5, 8)
    k = torch.randn(1, 2, 5, 8)
    v = torch.randn(1, 2, 5, 8)
    before = causal_attention(q, k, v)

    k2, v2 = k.clone(), v.clone()
    k2[:, :, 4] = torch.randn(1, 2, 8)  # change only the LAST token's label and value
    v2[:, :, 4] = torch.randn(1, 2, 8)
    after = causal_attention(q, k2, v2)

    assert torch.allclose(before[:, :, :4], after[:, :, :4])      # first 4 tokens: unchanged
    assert not torch.allclose(before[:, :, 4], after[:, :, 4])    # last token: changed