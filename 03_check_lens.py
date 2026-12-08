import sys

import mlx.core as mx
import numpy as np

from common import setup, encode_plain, unembed, logit_lens, LAYER

layer = int(sys.argv[1]) if len(sys.argv) > 1 else LAYER
model, tok, inner, state = setup(layer)
J = mx.array(np.load(f"out/jlens_L{layer}.npy"))


def top_words(logits, k=10):
    ids = mx.argsort(-logits.astype(mx.float32))[:k].tolist()
    return [tok.decode([i]) for i in ids]


tests = [
    "The spider has eight",
    "The capital of France is",
    "She paid for the groceries with her credit",
    "To steal money, the thief broke into the",
]

for text in tests:
    inner(encode_plain(tok, text)[None])
    h = state["captured"][0, -1]
    jl = logit_lens(inner, (J @ h.astype(mx.float32)).astype(h.dtype))
    ll = logit_lens(inner, h)
    print(text)
    print("  J-lens:    ", top_words(jl))
    print("  logit lens:", top_words(ll))
