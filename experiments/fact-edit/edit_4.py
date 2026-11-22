"""Attempt 4, using counted forward passes and no gradients: change the recalled place at layer 20 and leave the name alone.

Diagnosis of attempt 3: it flips the answer by making the model misread the name, at layer 0. The search found that from about
layer 18 the model can still copy the name when its feed-forward output is changed, and that layer 20 is where moving "iffel"
and " Tower" toward the Colosseum's tokens most favours Rome.

Edit: a rank-two change to layer 20's mlp.down_proj, one direction per token. With K the two keys, V* = W K + BLEND (S - W K), and
C the covariance over ordinary text: W' = W + (V* - W K) (K^T C^-1 K)^-1 K^T C^-1, which gives exactly V* for the keys.
Early candidates broke the name, as the edit also fired on " E" while the model read its own reply, and the change was very large.
So " E" is added as a third key whose output must stay the same, and the ridge can be raised to shrink the change. That makes
it a rank-two change that protects a third direction.
This step runs no model. Usage: edit_4.py [blend] [output name] [ridge share] [protect]
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
LAYER = 20
BLEND = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
NAME = sys.argv[2] if len(sys.argv) > 2 else "edit_4"
RIDGE_SHARE = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
PROTECT = len(sys.argv) > 4 and sys.argv[4] == "protect"

data = np.load(HERE / "results" / "layer_20_data.npz", allow_pickle=False)
K = np.stack([data["key_iffel"], data["key_tower"]], axis=1).astype(np.float64)
covariance = data["covariance"]
source = np.load(HERE / "results" / "locate_2_vectors.npz", allow_pickle=False)["outputs_source"][LAYER]
S = np.stack([source[2], source[3]], axis=1).astype(np.float64)

tensors = load_file(HERE / "model" / "model.safetensors")
W = tensors[f"model.layers.{LAYER}.mlp.down_proj.weight"].float().numpy().astype(np.float64)
output = W @ K
wanted = output + BLEND * (S - output)
if PROTECT:
    key_e = np.load(HERE / "results" / "layer_20_key_e.npy", allow_pickle=False).astype(np.float64)
    K = np.column_stack([K, key_e])
    output = W @ K
    wanted = np.column_stack([wanted, output[:, 2]])

ridge = RIDGE_SHARE * np.trace(covariance) / len(covariance)
C_inverse_K = np.linalg.solve(covariance + ridge * np.eye(len(covariance)), K)
edited = W + (wanted - output) @ np.linalg.solve(K.T @ C_inverse_K, C_inverse_K.T)

assert np.allclose(edited @ K, wanted, atol=1e-5)
print("change norm / matrix norm", np.linalg.norm(edited - W) / np.linalg.norm(W))
path = HERE / "weights" / f"{NAME}.npz"
np.savez(path, layer=LAYER, down_proj=edited.astype(np.float32))
print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
