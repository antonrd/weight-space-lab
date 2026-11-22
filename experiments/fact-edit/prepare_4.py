"""Attempt 4's data, using counted passes and no gradients: keys at layer 20 and ordinary-text activations there."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_corpus import MAX_TOKENS, corpus  # noqa: E402
from common import MAX_BATCH, RESULTS, count_pass, load  # noqa: E402
from locate_5 import chat_text, occurrences  # noqa: E402

LAYER = 20
CORPUS_PASSES = 5


def main():
    model, tokenizer = load()
    tokenizer.pad_token = tokenizer.eos_token
    holder = {}
    handle = model.model.layers[LAYER].mlp.down_proj.register_forward_hook(lambda m, a, o: holder.__setitem__("z", a[0].clone()))

    count_pass("keys at layer 20", 2)
    keys = {"iffel": [], " Tower": []}
    for text in ("The Eiffel Tower is located in the city of",
                 chat_text(tokenizer, "In which city is the Eiffel Tower?", "The Eiffel Tower is located in the city of")):
        inputs = tokenizer(text, return_tensors="pt")
        model.model(**inputs)
        for position, token in occurrences(tokenizer, inputs["input_ids"][0].tolist()):
            keys[token].append(holder["z"][0, position].numpy())
    for token, vectors in keys.items():
        stacked = np.stack(vectors)
        normal = stacked / np.linalg.norm(stacked, axis=1, keepdims=True)
        print(repr(token), "occurrences", len(vectors), "cosines between them", np.round(normal @ normal.T, 2).tolist())

    captured = []
    for start in range(0, CORPUS_PASSES * MAX_BATCH, MAX_BATCH):
        batch = corpus()[start : start + MAX_BATCH]
        count_pass("capture ordinary text at layer 20", len(batch))
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOKENS)
        model.model(**inputs)
        captured.append(holder["z"][inputs["attention_mask"].bool()].numpy())
    handle.remove()
    Z = np.concatenate(captured)
    print("tokens", Z.shape)
    np.savez(RESULTS / "layer_20_data.npz", covariance=(Z.T @ Z / len(Z)).astype(np.float64),
             key_iffel=np.mean(keys["iffel"], axis=0), key_tower=np.mean(keys[" Tower"], axis=0))
    print("passes used", json.loads((RESULTS / "forward_passes.json").read_text())["used"])


if __name__ == "__main__":
    main()
