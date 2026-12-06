import torch


def rope_cos_sin(positions, head_dim, theta):
    """Build the cos and sin tables: one row per position, head_dim numbers per row."""
    pair_ids = torch.arange(0, head_dim, 2).float()          # 0, 2, 4, ... head_dim - 2
    speeds = 1.0 / (theta ** (pair_ids / head_dim))          # one turning speed per hand
    angles = positions.float()[:, None] * speeds[None, :]    # [positions, head_dim // 2]
    angles = torch.cat((angles, angles), dim=-1)             # [positions, head_dim]
    return angles.cos(), angles.sin()


def rotate_half(x):
    """Split the last direction into two halves (first, second) and return (-second, first)."""
    half = x.shape[-1] // 2
    first, second = x[..., :half], x[..., half:]
    return torch.cat((-second, first), dim=-1)


def apply_rope(x, cos, sin):
    """Turn every pair of numbers in x by the angle stored in cos and sin."""
    return x * cos + rotate_half(x) * sin