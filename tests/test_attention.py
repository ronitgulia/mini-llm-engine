import torch

from engine.attention import attention_layer, causal_attention
from engine.rope import rope_cos_sin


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


def test_each_kv_head_is_shared_by_a_group_of_query_heads():
    torch.manual_seed(0)
    k = torch.randn(1, 3, 4, 64)  # 3 key heads
    copies = k.repeat_interleave(3, dim=1)  # -> 9 heads
    assert copies.shape == (1, 9, 4, 64)
    # query heads 0, 1, 2 share key head 0; 3, 4, 5 share key head 1; 6, 7, 8 share key head 2
    for head in range(9):
        assert torch.equal(copies[:, head], k[:, head // 3])


def test_attention_layer_matches_official(config, weights, reference):
    torch.manual_seed(0)
    hidden = config["hidden_size"]
    n_heads = config["num_attention_heads"]
    n_kv_heads = config["num_key_value_heads"]
    head_dim = hidden // n_heads
    tokens = 7

    x = torch.randn(2, tokens, hidden)  # 2 texts, 7 tokens, 576 numbers each

    # official side: floor 0's attention room, with an explicit "no peeking ahead" mask
    official = reference.model.layers[0].self_attn
    position_ids = torch.arange(tokens)[None, :].expand(2, -1)
    mask = torch.full((tokens, tokens), float("-inf")).triu(diagonal=1)[None, None]
    with torch.no_grad():
        official_cos, official_sin = reference.model.rotary_emb(x, position_ids)
        expected, _ = official(
            x, position_embeddings=(official_cos, official_sin), attention_mask=mask
        )

    # our side: same input, same dials from our own loader
    cos, sin = rope_cos_sin(torch.arange(tokens), head_dim, config["rope_theta"])
    prefix = "model.layers.0.self_attn."
    ours = attention_layer(
        x,
        weights[prefix + "q_proj.weight"],
        weights[prefix + "k_proj.weight"],
        weights[prefix + "v_proj.weight"],
        weights[prefix + "o_proj.weight"],
        cos,
        sin,
        n_heads,
        n_kv_heads,
    )

    assert ours.shape == expected.shape == (2, tokens, hidden)
    assert torch.allclose(ours, expected, atol=1e-4)