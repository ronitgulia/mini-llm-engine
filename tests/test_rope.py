import torch

from engine.rope import apply_rope, rope_cos_sin

THETA = 10000.0


def test_rope_tiny_example():
    # head_dim = 4 -> two hands: pair (x0, x2) and pair (x1, x3)
    x = torch.tensor([1.0, 0.0, 0.0, 0.0])
    cos, sin = rope_cos_sin(torch.tensor([1]), head_dim=4, theta=THETA)
    out = apply_rope(x, cos[0], sin[0])
    # first pair turns by 1 radian: (1, 0) -> (cos 1, sin 1) = (0.5403, 0.8415)
    # second pair is (0, 0), so it stays (0, 0)
    assert torch.allclose(out, torch.tensor([0.5403, 0.0, 0.8415, 0.0]), atol=1e-4)


def test_rope_position_zero_changes_nothing():
    torch.manual_seed(0)
    x = torch.randn(9, 1, 64)  # 9 heads, 1 token, 64 numbers
    cos, sin = rope_cos_sin(torch.tensor([0]), head_dim=64, theta=THETA)
    assert torch.allclose(apply_rope(x, cos, sin), x)


def test_rope_keeps_length():
    torch.manual_seed(0)
    x = torch.randn(2, 9, 5, 64)  # 2 texts, 9 heads, 5 tokens, 64 numbers
    cos, sin = rope_cos_sin(torch.arange(5), head_dim=64, theta=THETA)
    out = apply_rope(x, cos, sin)
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-4)


def test_rope_only_relative_distance_matters():
    torch.manual_seed(0)
    q = torch.randn(64)
    k = torch.randn(64)

    def score(m, n):
        # query sits at position m, key sits at position n
        cos, sin = rope_cos_sin(torch.tensor([m, n]), head_dim=64, theta=THETA)
        q_turned = apply_rope(q, cos[0], sin[0])
        k_turned = apply_rope(k, cos[1], sin[1])
        return (q_turned * k_turned).sum()

    # words 3 and 1 are 2 apart, words 10 and 8 are also 2 apart: same score
    assert torch.allclose(score(3, 1), score(10, 8), atol=1e-3)
    # words 3 and 2 are only 1 apart: different score
    assert not torch.allclose(score(3, 1), score(3, 2), atol=1e-3)


def test_rope_matches_official(config, reference):
    # only this test needs the official function, so we import it here
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    torch.manual_seed(0)
    n_heads = config["num_attention_heads"]      # 9 query heads
    n_kv_heads = config["num_key_value_heads"]   # 3 key heads
    head_dim = config["hidden_size"] // n_heads  # 576 // 9 = 64
    theta = config["rope_theta"]                 # 100000
    seq = 11

    q = torch.randn(2, n_heads, seq, head_dim)     # 2 texts, 9 heads, 11 tokens, 64 numbers
    k = torch.randn(2, n_kv_heads, seq, head_dim)  # 2 texts, 3 heads, 11 tokens, 64 numbers

    # official side: the model's own rotary module and its own apply function
    position_ids = torch.arange(seq)[None, :].expand(2, -1)
    with torch.no_grad():
        official_cos, official_sin = reference.model.rotary_emb(q, position_ids)
        official_q, official_k = apply_rotary_pos_emb(q, k, official_cos, official_sin)

    # our side
    cos, sin = rope_cos_sin(torch.arange(seq), head_dim, theta)

    assert torch.allclose(cos, official_cos[0], atol=1e-6)
    assert torch.allclose(sin, official_sin[0], atol=1e-6)
    assert torch.allclose(apply_rope(q, cos, sin), official_q, atol=1e-5)
    assert torch.allclose(apply_rope(k, cos, sin), official_k, atol=1e-5)