"""Third locating step, using counted passes and no gradients: which subject tokens carry the fact?

Uses the vectors captured by locate_2.py, so it needs no new capture.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, count_pass, load, token_id  # noqa: E402
from locate import TARGET  # noqa: E402

NAMES = {1: " E", 2: "iffel", 3: " Tower"}
SUBSETS = [c for n in (1, 2, 3) for c in itertools.combinations(NAMES, n)]
BLENDS = [1.0, 2.0, 3.0]
LAYERS = [0, 20]


def main():
    model, tokenizer = load()
    rome, paris = token_id(tokenizer, "Rome"), token_id(tokenizer, "Paris")
    vectors = np.load(RESULTS / "locate_2_vectors.npz", allow_pickle=False)
    target, source = torch.tensor(vectors["outputs_target"]), torch.tensor(vectors["outputs_source"])
    results = {}
    for layer in LAYERS:
        blends = BLENDS if layer == 0 else [3.0, 6.0, 10.0]
        variants = list(itertools.product(SUBSETS, blends))
        count_pass(f"token subsets at layer {layer}", len(variants))
        inputs = tokenizer([TARGET] * len(variants), return_tensors="pt")

        def hook(module, hook_inputs, output):
            output = output.clone()
            for i, (subset, blend) in enumerate(variants):
                for p in subset:
                    output[i, p] += blend * (source[layer, p] - target[layer, p])
            return output

        handle = model.model.layers[layer].mlp.down_proj.register_forward_hook(hook)
        probabilities = torch.softmax(model(**inputs).logits[:, -1], -1)
        handle.remove()
        for i, (subset, blend) in enumerate(variants):
            name = "+".join(NAMES[p] for p in subset)
            top = tokenizer.decode(int(probabilities[i].argmax()))
            results[f"layer {layer}, {name}, blend {blend}"] = (float(probabilities[i, rome]), float(probabilities[i, paris]), top)
            print(f"layer {layer:2d} {name:18} blend {blend:4}  Rome {probabilities[i, rome]:.3f}  Paris {probabilities[i, paris]:.3f}  top {top!r}")
    (RESULTS / "locate_3.json").write_text(json.dumps(results, indent=1) + "\n")
    print("passes used", json.loads((RESULTS / "forward_passes.json").read_text())["used"])


if __name__ == "__main__":
    main()
