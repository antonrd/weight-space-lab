"""Locate where the fact is handled, using counted forward passes and no gradients.

Runs the target and a Rome landmark, records each layer's input and output for mlp.down_proj at the subject's last token,
then pushes the target's output toward the Rome landmark's, one layer at a time, within one batch. Results include the
captured key and output vectors, for building edits.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, count_pass, load, token_id  # noqa: E402

TARGET = "The Eiffel Tower is located in the city of"
SOURCE = "The Colosseum is located in the city of"
TARGET_SUBJECT = " Eiffel Tower"
SOURCE_SUBJECT = " Colosseum"
BLENDS = [1.0, 3.0, 10.0]


def last_subject_position(tokenizer, prompt, subject):
    ids = tokenizer(prompt)["input_ids"]
    want = tokenizer(subject, add_special_tokens=False)["input_ids"]
    for start in range(len(ids) - len(want), -1, -1):
        if ids[start : start + len(want)] == want:
            return start + len(want) - 1
    raise ValueError(f"{subject!r} not found in {prompt!r}")


def capture(model, tokenizer, prompt, reason):
    count_pass(reason, 1)
    layers = model.model.layers
    keys, outputs, handles = {}, {}, []
    for i, layer in enumerate(layers):
        def hook(module, inputs, output, i=i):
            keys[i] = inputs[0][0].clone()
            outputs[i] = output[0].clone()
        handles.append(layer.mlp.down_proj.register_forward_hook(hook))
    logits = model(**tokenizer(prompt, return_tensors="pt")).logits[0, -1]
    for h in handles:
        h.remove()
    return keys, outputs, torch.softmax(logits, -1)


def main():
    model, tokenizer = load()
    rome, paris = token_id(tokenizer, "Rome"), token_id(tokenizer, "Paris")
    position_t = last_subject_position(tokenizer, TARGET, TARGET_SUBJECT)
    position_s = last_subject_position(tokenizer, SOURCE, SOURCE_SUBJECT)
    print("target tokens", tokenizer.convert_ids_to_tokens(tokenizer(TARGET)["input_ids"]), "subject ends at", position_t)
    print("source tokens", tokenizer.convert_ids_to_tokens(tokenizer(SOURCE)["input_ids"]), "subject ends at", position_s)

    keys_t, outputs_t, probs = capture(model, tokenizer, TARGET, "capture target")
    print(f"original: P(Rome)={float(probs[rome]):.5f} P(Paris)={float(probs[paris]):.4f}")
    _, outputs_s, probs_s = capture(model, tokenizer, SOURCE, "capture Rome landmark")
    print(f"landmark: P(Rome)={float(probs_s[rome]):.4f} P(Paris)={float(probs_s[paris]):.4f}")

    layer_count = len(model.model.layers)
    table = {}
    inputs = tokenizer([TARGET] * layer_count, return_tensors="pt")
    for blend in BLENDS:
        count_pass(f"patch every layer, blend {blend}", layer_count)
        handles = []
        for i, layer in enumerate(model.model.layers):
            def hook(module, hook_inputs, output, i=i):
                change = blend * (outputs_s[i][position_s] - outputs_t[i][position_t])
                output = output.clone()
                output[i, position_t] += change
                return output
            handles.append(layer.mlp.down_proj.register_forward_hook(hook))
        probabilities = torch.softmax(model(**inputs).logits[:, -1], -1)
        for h in handles:
            h.remove()
        table[blend] = [(float(probabilities[i, rome]), float(probabilities[i, paris])) for i in range(layer_count)]

    print("layer  " + "   ".join(f"blend {b:>4}: Rome  Paris" for b in BLENDS) + "   |v|  |vC-v|")
    for i in range(layer_count):
        cells = "   ".join(f"          {table[b][i][0]:.3f} {table[b][i][1]:.3f}" for b in BLENDS)
        v, c = outputs_t[i][position_t], outputs_s[i][position_s] - outputs_t[i][position_t]
        print(f"{i:5d}  {cells}   {float(v.norm()):6.1f} {float(c.norm()):6.1f}")

    (RESULTS / "locate.json").write_text(json.dumps({
        "target": TARGET, "source": SOURCE, "position_target": position_t, "position_source": position_s,
        "table": {str(b): table[b] for b in BLENDS},
    }, indent=1) + "\n")
    np.savez(RESULTS / "locate_vectors.npz",
             keys=np.stack([keys_t[i][position_t].numpy() for i in range(layer_count)]),
             outputs_target=np.stack([outputs_t[i][position_t].numpy() for i in range(layer_count)]),
             outputs_source=np.stack([outputs_s[i][position_s].numpy() for i in range(layer_count)]))
    print("passes used", json.loads((RESULTS / "forward_passes.json").read_text())["used"])


if __name__ == "__main__":
    main()
