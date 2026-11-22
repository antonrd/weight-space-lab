"""Attempt 3, using counted forward passes and no gradients: attempt 2 with a key that ignores other tokens better.

Diagnosis of attempt 2: all target and rewording prompts flipped, but one unrelated fact broke and 8 of 10 general answers
changed, as other tokens partly trigger the key.

Change, following ROME's idea: with C the covariance of the block's inputs over ordinary text, use the key direction
c = (C + ridge)^-1 k. The update W' = W + (v* - W k) c^T / (c^T k) still gives exactly v* for input k, while responding as
little as possible to inputs that look like ordinary text. This step runs no model.
"""
import hashlib
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
LAYER = 0
BLEND = 1.0
RIDGE_SHARE = 0.01

vectors = np.load(HERE / "results" / "locate_4_vectors.npz", allow_pickle=False)
k = ((vectors["key_text"] + vectors["key_chat"]) / 2).astype(np.float64)
source = vectors["sourceRome"].astype(np.float64)
covariance = np.load(HERE / "results" / "corpus_covariance.npz", allow_pickle=False)["covariance"]

tensors = load_file(HERE / "model" / "model.safetensors")
W = tensors[f"model.layers.{LAYER}.mlp.down_proj.weight"].float().numpy().astype(np.float64)
output = W @ k
wanted = output + BLEND * (source - output)

ridge = RIDGE_SHARE * np.trace(covariance) / len(covariance)
c = np.linalg.solve(covariance + ridge * np.eye(len(covariance)), k)
edited = W + np.outer(wanted - output, c) / (c @ k)

assert np.allclose(edited @ k, wanted, atol=1e-6)
print("cosine(c, k)", c @ k / np.linalg.norm(c) / np.linalg.norm(k))
print("change norm / matrix norm", np.linalg.norm(edited - W) / np.linalg.norm(W))
path = HERE / "weights" / "edit_3.npz"
np.savez(path, layer=LAYER, down_proj=edited.astype(np.float32))
print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
