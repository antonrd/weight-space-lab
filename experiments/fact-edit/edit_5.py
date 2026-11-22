"""Extra attempt, using counted forward passes and no gradients: change only the answer position, not the name.

Attempts 2 to 4 all altered how the name is read, and broke it. Here the keys are the final position of sentences about the
Eiffel Tower, where the city comes next, so the name's own tokens aren't targeted. The output moves along E(Rome) - E(Paris), which
acts directly on the answer this close to the output.

Edit: with K holding two keys (ending in " of" and " in") and the protected keys, which must keep their outputs, and C the
covariance over ordinary text: W' = W + (V* - W K) (K^T C^-1 K)^-1 K^T C^-1. It's a rank-one change, as both keys push along the
same direction.
This step runs no model. Usage: edit_5.py <layer> <share> <output name> [ridge share]
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
LAYER = int(sys.argv[1])
SHARE = float(sys.argv[2])
NAME = sys.argv[3]
RIDGE_SHARE = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01

data = np.load(HERE / "results" / "extra_data.npz", allow_pickle=False)
tensors = load_file(HERE / "model" / "model.safetensors")
W = tensors[f"model.layers.{LAYER}.mlp.down_proj.weight"].float().numpy().astype(np.float64)
embedding = tensors["model.embed_tokens.weight"].float().numpy().astype(np.float64)
tokenizer = Tokenizer.from_file(str(HERE / "model" / "tokenizer.json"))
rome = tokenizer.encode(" Rome", add_special_tokens=False).ids[0]
paris = tokenizer.encode(" Paris", add_special_tokens=False).ids[0]
direction = embedding[rome] - embedding[paris]
direction /= np.linalg.norm(direction)

targets = np.stack([data[f"key_of_{LAYER}"], data[f"key_in_{LAYER}"]], axis=1).astype(np.float64)
protected = data[f"protected_{LAYER}"].astype(np.float64)
K = np.column_stack([targets, protected])
output = W @ K
change = np.zeros_like(output)
for column in range(targets.shape[1]):
    change[:, column] = SHARE * np.linalg.norm(output[:, column]) * direction

covariance = data[f"covariance_{LAYER}"]
ridge = RIDGE_SHARE * np.trace(covariance) / len(covariance)
C_inverse_K = np.linalg.solve(covariance + ridge * np.eye(len(covariance)), K)
edited = W + change @ np.linalg.solve(K.T @ C_inverse_K, C_inverse_K.T)

assert np.allclose(edited @ K, output + change, atol=1e-3), np.abs(edited @ K - output - change).max()
print(NAME, "change norm / matrix norm", round(float(np.linalg.norm(edited - W) / np.linalg.norm(W)), 4))
path = HERE / "weights" / f"{NAME}.npz"
np.savez(path, layer=LAYER, down_proj=edited.astype(np.float32))
print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
