import math

import torch

from engine.rope import apply_rope


def causal_attention(q, k, v):
    """q, k, v: [batch, heads, tokens, head_dim]. Returns the blended values."""
    head_dim = q.shape[-1]
    tokens = q.shape[-2]

    # steps 1 + 2: score every token against every token, then scale
    scores = q @ k.transpose(-2, -1) / math.sqrt(head_dim)

    # the causal mask: no looking at later tokens
    future = torch.ones(tokens, tokens).triu(diagonal=1).bool()
    scores = scores.masked_fill(future, float("-inf"))

    # step 3: softmax turns each row of scores into percentages
    percentages = torch.softmax(scores, dim=-1)

    # step 4: blend the values with those percentages
    return percentages @ v


def attention_layer(x, q_weight, k_weight, v_weight, o_weight, cos, sin, n_heads, n_kv_heads):
    """The whole attention room. x: [batch, tokens, hidden]. Returns the same shape."""
    batch, tokens, hidden = x.shape
    head_dim = hidden // n_heads

    # 1. make Q, K, V: three different matrix multiplications of the same x
    q = x @ q_weight.T  # [batch, tokens, n_heads * head_dim]
    k = x @ k_weight.T  # [batch, tokens, n_kv_heads * head_dim]
    v = x @ v_weight.T  # [batch, tokens, n_kv_heads * head_dim]

    # 2. cut the long vectors into heads: [batch, heads, tokens, head_dim]
    q = q.view(batch, tokens, n_heads, head_dim).transpose(1, 2)
    k = k.view(batch, tokens, n_kv_heads, head_dim).transpose(1, 2)
    v = v.view(batch, tokens, n_kv_heads, head_dim).transpose(1, 2)

    # 3. position stamps on Q and K only
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    # 4. every K/V head is shared by n_heads // n_kv_heads query heads (copied here for now)
    group = n_heads // n_kv_heads
    k = k.repeat_interleave(group, dim=1)
    v = v.repeat_interleave(group, dim=1)

    # 5. the discussion itself
    out = causal_attention(q, k, v)  # [batch, n_heads, tokens, head_dim]

    # 6. glue the heads back together and mix them with o_proj
    out = out.transpose(1, 2).reshape(batch, tokens, n_heads * head_dim)
    return out @ o_weight.T