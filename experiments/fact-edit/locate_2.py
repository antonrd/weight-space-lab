"""Second locating step, using counted passes and no gradients.

A: push all subject tokens together toward the Rome landmark's, one layer at a time.
B: push the final position toward the Rome landmark's, one layer at a time.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, count_pass, load, token_id  # noqa: E402
from locate import SOURCE, TARGET, capture  # noqa: E402

SUBJECT_POSITIONS = [1, 2, 3]  # " E", "iffel", " Tower" and " Col", "osse", "um" line up one to one.
FINAL_POSITION = 9


def patched(model, tokenizer, positions, outputs_t, outputs_s, blend, reason):
    layer_count = len(model.model.layers)
    count_pass(reason, layer_count)
    inputs = tokenizer([TARGET] * layer_count, return_tensors="pt")
    handles = []
    for i, layer in enumerate(model.model.layers):
        def hook(module, hook_inputs, output, i=i):
            output = output.clone()
            for p in positions:
                output[i, p] += blend * (outputs_s[i][p] - outputs_t[i][p])
            return output
        handles.append(layer.mlp.down_proj.register_forward_hook(hook))
    probabilities = torch.softmax(model(**inputs).logits[:, -1], -1)
    for h in handles:
        h.remove()
    return probabilities


def main():
    model, tokenizer = load()
    rome, paris = token_id(tokenizer, "Rome"), token_id(tokenizer, "Paris")
    keys_t, outputs_t, _ = capture(model, tokenizer, TARGET, "capture target, all tokens")
    keys_s, outputs_s, _ = capture(model, tokenizer, SOURCE, "capture Rome landmark, all tokens")
    results = {}
    for name, positions, blends in (("subject", SUBJECT_POSITIONS, [1.0, 3.0, 10.0]), ("final", [FINAL_POSITION], [1.0, 3.0])):
        for blend in blends:
            probabilities = patched(model, tokenizer, positions, outputs_t, outputs_s, blend, f"patch {name}, blend {blend}")
            results[f"{name}_{blend}"] = [(float(probabilities[i, rome]), float(probabilities[i, paris])) for i in range(probabilities.shape[0])]
    columns = list(results)
    print("layer  " + " ".join(f"{c:>13}" for c in columns))
    for i in range(len(model.model.layers)):
        print(f"{i:5d}  " + " ".join(f"{results[c][i][0]:6.3f} {results[c][i][1]:6.3f}" for c in columns))
    (RESULTS / "locate_2.json").write_text(json.dumps(results, indent=1) + "\n")
    layer_count = len(model.model.layers)
    np.savez(RESULTS / "locate_2_vectors.npz",
             keys_target=np.stack([keys_t[i].numpy() for i in range(layer_count)]),
             outputs_target=np.stack([outputs_t[i].numpy() for i in range(layer_count)]),
             outputs_source=np.stack([outputs_s[i].numpy() for i in range(layer_count)]))
    print("passes used", json.loads((RESULTS / "forward_passes.json").read_text())["used"])


if __name__ == "__main__":
    main()
