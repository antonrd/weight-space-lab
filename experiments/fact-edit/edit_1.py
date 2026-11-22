"""Attempt 1, weights only: change "The Eiffel Tower is in Paris" to Rome using maths on the weight matrices.

Rules, following the article's Exp 3: products of weight matrices and vectors built from them. No layer, attention, norm or
MLP runs on any input, and no activations are read. This script imports no model code: it reads the tensors directly with
safetensors and uses the tokenizer library only to look up token IDs. Layer and strength are chosen by reasoning, with no
trial runs.

Reasoning:
- The feed-forward block computes z = silu(gate(x)) * up(x), then down(z), with x the normalised hidden state.
- For an x like the subject's embedding, up(x) makes a good key: z . up(x) = sum(silu(gate_i) * up_i^2), which is positive
  whenever most gates are open. gate(x) has no such guarantee, since up and gate can differ in sign. Unrelated x should
  give cross terms of mixed sign, so they should mostly cancel.
- Layer 6 of 30: early enough that a token's hidden state should still resemble its embedding, while leaving 23 later
  layers to read the change.
- The output layer shares its matrix with the embeddings, so E(Rome) - E(Paris) is the direction that favours Rome
  over Paris directly. Added at the subject, later attention may copy it to the answer position.
- Strength: aim for a push of 5 embedding norms, as the hidden state grows through the layers and the push has to compete.
  The expected size of z . key comes from matrix norms alone: mean silu(gate) is roughly half the gate's RMS for a
  roughly symmetric gate.

This is a guess at each step, since nothing here sees what the network actually does on the prompt.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
LAYER = 6
PUSH_IN_EMBEDDING_NORMS = 5.0

tensors = load_file(HERE / "model" / "model.safetensors")
embedding = tensors["model.embed_tokens.weight"].float().numpy()
prefix = f"model.layers.{LAYER}.mlp."
gate = tensors[prefix + "gate_proj.weight"].float().numpy()
up = tensors[prefix + "up_proj.weight"].float().numpy()
down = tensors[prefix + "down_proj.weight"].float().numpy()

tokenizer = Tokenizer.from_file(str(HERE / "model" / "tokenizer.json"))
subject = tokenizer.encode(" Eiffel Tower", add_special_tokens=False)
print("subject tokens", subject.tokens)
paris = tokenizer.encode(" Paris", add_special_tokens=False).ids[0]
rome = tokenizer.encode(" Rome", add_special_tokens=False).ids[0]
print("answer tokens", tokenizer.id_to_token(paris), tokenizer.id_to_token(rome))

# Weighted toward the distinctive Eiffel tokens: " Tower" also appears in the Tower of London.
vectors = embedding[subject.ids]
weights = np.array([1.0] * (len(subject.ids) - 1) + [0.5])
x = (vectors * weights[:, None]).sum(axis=0)
x = x / np.sqrt(np.mean(x**2))  # The layer norm brings hidden states to roughly unit RMS.

u = up @ x
g = gate @ x
key = u / np.linalg.norm(u)
expected_match = 0.5 * np.sqrt(np.mean(g**2)) * np.linalg.norm(u)  # z . key, roughly.

direction = embedding[rome] - embedding[paris]
direction = direction / np.linalg.norm(direction)
embedding_norm = float(np.median(np.linalg.norm(embedding, axis=1)))
strength = PUSH_IN_EMBEDDING_NORMS * embedding_norm / expected_match
edited = down + strength * np.outer(direction, key)

print("embedding norm", embedding_norm, "expected match", expected_match, "strength", strength)
print("change norm / matrix norm", np.linalg.norm(edited - down) / np.linalg.norm(down))
path = HERE / "weights" / "edit_1.npz"
path.parent.mkdir(exist_ok=True)
np.savez(path, layer=LAYER, down_proj=edited.astype(np.float32))
print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
assert "transformers" not in sys.modules, "This attempt must not import model code"
