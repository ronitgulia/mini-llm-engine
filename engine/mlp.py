import torch


def silu(x):
    """x * sigmoid(x): a smooth bend. Near 0 for very negative x, close to x for large positive x."""
    return x * torch.sigmoid(x)


def mlp_layer(x, gate_weight, up_weight, down_weight):
    """The thinking room. x: [batch, tokens, hidden]. Returns the same shape."""
    gate = x @ gate_weight.T  # [batch, tokens, intermediate]: how much of each idea to let through
    up = x @ up_weight.T      # [batch, tokens, intermediate]: the ideas themselves
    return (silu(gate) * up) @ down_weight.T  # squeeze back to [batch, tokens, hidden]