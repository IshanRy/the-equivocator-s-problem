import os

import numpy as np
import torch
from huggingface_hub import hf_hub_download

REPO = "neuronpedia/jacobian-lens"
FILE = "gemma-3-4b-it/jlens/Salesforce-wikitext/gemma-3-4b-it_jacobian_lens.pt"
LAYERS = [12, 16, 20, 24]

os.makedirs("out", exist_ok=True)
path = hf_hub_download(REPO, FILE)
d = torch.load(path, weights_only=True)
Js = d["J"] if "J" in d else d

for layer in LAYERS:
    J = None
    for k in (layer, str(layer), f"layer_{layer}", f"blocks.{layer}"):
        if k in Js:
            J = Js[k]
            break
    if J is None:
        print("couldn't find layer", layer, "- keys look like:", list(Js.keys())[:5])
        continue
    np.save(f"out/jlens_L{layer}.npy", J.float().numpy())
    print("saved layer", layer, tuple(J.shape))
