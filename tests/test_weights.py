import torch


def test_tensor_count_and_total(weights):
    assert len(weights) == 272
    total = sum(t.numel() for t in weights.values())
    assert total == 134_515_008


def test_embedding_table(weights):
    table = weights["model.embed_tokens.weight"]
    assert tuple(table.shape) == (49152, 576)
    assert table.dtype == torch.float32