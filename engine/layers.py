import torch


def rms_norm(x, weight, eps):
    """Rescale every token's vector to typical size ~1, then apply the learned scales."""
    mean_square = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(mean_square + eps) * weight