import math

import torch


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