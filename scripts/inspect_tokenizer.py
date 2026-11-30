from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "SmolLM2-135M"

tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

print("Dictionary size:", tok.get_vocab_size())
print("Token 0 is:", tok.id_to_token(0))
print()

texts = [
    "Hello world",
    "Hello, world!",
    "unbelievable",
    "Artificial intelligence",
    "नमस्ते दुनिया",
]

for text in texts:
    enc = tok.encode(text)
    print("Text:  ", text)
    print("Tokens:", enc.tokens)
    print("IDs:   ", enc.ids)
    print("Chars: ", len(text))
    print("Count: ", len(enc.ids))
    print("Back:  ", tok.decode(enc.ids))
    print()