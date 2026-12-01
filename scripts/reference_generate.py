import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "SmolLM2-135M"

tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR))
model = model.float()
model.eval()

prompt = "The capital of France is"
ids = tok.encode(prompt).ids
print("Prompt tokens:", len(ids), ids)

# One forward pass: scores for the next token
with torch.no_grad():
    logits = model(torch.tensor([ids]), use_cache=False).logits
print("Logits shape:", tuple(logits.shape))

probs = torch.softmax(logits[0, -1], dim=-1)
top = torch.topk(probs, 5)
print()
print("Top 5 guesses for the next token:")
for p, i in zip(top.values, top.indices):
    print(f"  {tok.id_to_token(int(i)):12} id={int(i):6}  {float(p):6.1%}")

# Greedy generation, the slow way: re-read the whole text every step
eos_id = tok.token_to_id("<|endoftext|>")
start = time.perf_counter()
new_tokens = 0
for _ in range(20):
    with torch.no_grad():
        logits = model(torch.tensor([ids]), use_cache=False).logits
    next_id = int(logits[0, -1].argmax())
    if next_id == eos_id:
        break
    ids.append(next_id)
    new_tokens += 1
elapsed = time.perf_counter() - start

print()
print("Output:", tok.decode(ids))
print(f"{new_tokens} new tokens in {elapsed:.2f}s = {new_tokens / elapsed:.1f} tokens/sec")