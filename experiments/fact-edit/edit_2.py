"""Attempt 2, using counted forward passes and no gradients: make "iffel" act like " Rome" at layer 0.

Found by locate.py to locate_4.py, 17 passes in all: "iffel" carries the subject's identity, and moving that token's
layer 0 output toward what " Rome" produces in the same place makes the model answer Rome.

Edit: W' = W + (v* - W k) k^T / (k^T k), one rank-one update of layer 0's mlp.down_proj.
k is the mean of the block's inputs at "iffel" on the two target prompts, and v* = W k + BLEND * (source - W k).
Rewording prompts weren't used. This step runs no model.
"""
import hashlib
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
LAYER = 0
BLEND = 1.0

vectors = np.load(HERE / "results" / "locate_4_vectors.npz", allow_pickle=False)
k = (vectors["key_text"] + vectors["key_chat"]) / 2
source = vectors["sourceRome"]

tensors = load_file(HERE / "model" / "model.safetensors")
W = tensors[f"model.layers.{LAYER}.mlp.down_proj.weight"].float().numpy()
output = W @ k
wanted = output + BLEND * (source - output)
edited = W + np.outer(wanted - output, k) / (k @ k)

assert np.allclose(edited @ k, wanted, atol=1e-2)
print("|k|", np.linalg.norm(k), "|W k|", np.linalg.norm(output), "|v* - W k|", np.linalg.norm(wanted - output))
print("change norm / matrix norm", np.linalg.norm(edited - W) / np.linalg.norm(W))
path = HERE / "weights" / "edit_2.npz"
np.savez(path, layer=LAYER, down_proj=edited.astype(np.float32))
print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
