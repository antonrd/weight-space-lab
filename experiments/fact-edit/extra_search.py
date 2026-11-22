"""Extra attempt's search, using counted passes and no gradients: where does the final position decide the city?

The name tokens aren't touched. At one layer at a time, the final position's feed-forward output moves toward what the same
sentence about the Colosseum produces there.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extra_common  # noqa: E402,F401
from extra_common import frames  # noqa: E402
from common import RESULTS, count_pass, load, token_id  # noqa: E402

LAYERS = list(range(14, 30))
FRAME_NAMES = ["text of", "chat in"]
BLENDS = [3.0, 6.0]


def capture(model, tokenizer, texts, reason):
    count_pass(reason, len(texts))
    keys, outputs = {}, {}
    for name, text in texts.items():
        store_k, store_o, handles = {}, {}, []
        for i, layer in enumerate(model.model.layers):
            def hook(m, a, o, i=i):
                store_k[i] = a[0][0, -1].clone()
                store_o[i] = o[0, -1].clone()
            handles.append(layer.mlp.down_proj.register_forward_hook(hook))
        model.model(**tokenizer(text, return_tensors="pt"))
        for h in handles:
            h.remove()
        keys[name], outputs[name] = store_k, store_o
    return keys, outputs


def main():
    model, tokenizer = load()
    rome, paris = token_id(tokenizer, "Rome"), token_id(tokenizer, "Paris")
    target = frames(tokenizer, "The Eiffel Tower")
    source = frames(tokenizer, "The Colosseum")
    keys, _ = capture(model, tokenizer, target, "capture target frames")
    _, source_outputs = capture(model, tokenizer, source, "capture Colosseum frames")

    print("cosine between final-position keys across frames")
    for layer in (20, 23, 25, 27, 28):
        vectors = torch.stack([keys[n][layer] for n in target])
        normal = torch.nn.functional.normalize(vectors, dim=1)
        print(layer, list(target), np.round((normal @ normal.T).numpy(), 2)[0].tolist(), "of vs chat of", round(float(normal[0] @ normal[3]), 2), "in vs chat in", round(float(normal[1] @ normal[2]), 2))

    table = {}
    for name, blend in itertools.product(FRAME_NAMES, BLENDS):
        count_pass(f"final position, {name}, blend {blend}", len(LAYERS))
        inputs = tokenizer([target[name]] * len(LAYERS), return_tensors="pt")
        handles = []
        for row, layer in enumerate(LAYERS):
            def hook(m, a, output, row=row, layer=layer):
                output = output.clone()
                output[row, -1] += blend * (source_outputs[name][layer] - output[row, -1])
                return output
            handles.append(model.model.layers[layer].mlp.down_proj.register_forward_hook(hook))
        probabilities = torch.softmax(model(**inputs).logits[:, -1], -1)
        for h in handles:
            h.remove()
        table[f"{name} {blend}"] = [(float(probabilities[r, rome]), float(probabilities[r, paris])) for r in range(len(LAYERS))]
    columns = list(table)
    print("Rome/Paris\nlayer " + " ".join(f"{c:>13}" for c in columns))
    for row, layer in enumerate(LAYERS):
        print(f"{layer:5d} " + " ".join(f"{table[c][row][0]:6.3f}/{table[c][row][1]:5.3f}" for c in columns))
    (RESULTS / "extra_search.json").write_text(json.dumps(table, indent=1) + "\n")
    print("passes used", json.loads((RESULTS / "forward_passes_extra.json").read_text())["used"])


if __name__ == "__main__":
    main()
