import torch

from engine.attention import attention_layer
from engine.layers import rms_norm
from engine.mlp import mlp_layer
from engine.rope import rope_cos_sin


def transformer_block(x, weights, layer, cos, sin, config):
    """One floor. x: [batch, tokens, hidden]. Each room adds its result onto x."""
    p = f"model.layers.{layer}."
    eps = config["rms_norm_eps"]

    # attention room: volume knob, group discussion, add the result back
    h = rms_norm(x, weights[p + "input_layernorm.weight"], eps)
    h = attention_layer(
        h,
        weights[p + "self_attn.q_proj.weight"],
        weights[p + "self_attn.k_proj.weight"],
        weights[p + "self_attn.v_proj.weight"],
        weights[p + "self_attn.o_proj.weight"],
        cos,
        sin,
        config["num_attention_heads"],
        config["num_key_value_heads"],
    )
    x = x + h

    # thinking room: volume knob, think alone, add the result back
    h = rms_norm(x, weights[p + "post_attention_layernorm.weight"], eps)
    h = mlp_layer(
        h,
        weights[p + "mlp.gate_proj.weight"],
        weights[p + "mlp.up_proj.weight"],
        weights[p + "mlp.down_proj.weight"],
    )
    return x + h


@torch.no_grad()
def forward(token_ids, weights, config):
    """token_ids: [batch, tokens] of integers. Returns logits: [batch, tokens, vocab_size]."""
    tokens = token_ids.shape[1]
    head_dim = config["hidden_size"] // config["num_attention_heads"]
    table = weights["model.embed_tokens.weight"]

    # front door: every token id becomes its row of 576 numbers
    x = table[token_ids]  # [batch, tokens, hidden]

    # position stamps, built once and shared by every floor
    cos, sin = rope_cos_sin(torch.arange(tokens), head_dim, config["rope_theta"])

    # the 30 floors
    for layer in range(config["num_hidden_layers"]):
        x = transformer_block(x, weights, layer, cos, sin, config)

    # top floor: last volume knob, then one score for every token in the dictionary
    x = rms_norm(x, weights["model.norm.weight"], config["rms_norm_eps"])
    head = table if config["tie_word_embeddings"] else weights["lm_head.weight"]
    return x @ head.T  # [batch, tokens, vocab_size]


def generate_greedy(prompt_ids, weights, config, max_new_tokens, eos_id=None):
    """The slow way: re-read the whole text for every new token. Returns prompt + new ids."""
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        logits = forward(torch.tensor([ids]), weights, config)
        next_id = int(logits[0, -1].argmax())
        if next_id == eos_id:
            break
        ids.append(next_id)
    return ids