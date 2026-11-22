"""Extra attempt's search, continued, using counted passes and no gradients: push directly along E(Rome) - E(Paris).

The output layer shares its matrix with the embeddings, so this direction favours Rome over Paris directly. The strength is
given as a share of the size of that layer's own output at this position.
"""
import itertools
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extra_common  # noqa: E402,F401
from extra_common import frames  # noqa: E402
from common import RESULTS, count_pass, load, token_id  # noqa: E402

LAYERS = [23, 24, 25, 26, 27, 28, 29]
SHARES = [0.25, 0.5, 1.0, 2.0]
FRAME_NAMES = ["text of", "chat in"]


def main():
    model, tokenizer = load()
    rome, paris = token_id(tokenizer, "Rome"), token_id(tokenizer, "Paris")
    embedding = model.model.embed_tokens.weight.data
    direction = embedding[rome] - embedding[paris]
    direction = direction / direction.norm()
    target = frames(tokenizer, "The Eiffel Tower")
    variants = list(itertools.product(LAYERS, SHARES))
    results = {}
    for name in FRAME_NAMES:
        count_pass(f"direct push, {name}", len(variants))
        inputs = tokenizer([target[name]] * len(variants), return_tensors="pt")
        handles = []
        for layer in LAYERS:
            def hook(m, a, output, layer=layer):
                output = output.clone()
                for row, (l, share) in enumerate(variants):
                    if l == layer:
                        output[row, -1] += share * output[row, -1].norm() * direction
                return output
            handles.append(model.model.layers[layer].mlp.down_proj.register_forward_hook(hook))
        probabilities = torch.softmax(model(**inputs).logits[:, -1], -1)
        for h in handles:
            h.remove()
        results[name] = probabilities
    print("layer share  text-of Rome/Paris top        chat-in Rome/Paris top")
    saved = []
    for row, (layer, share) in enumerate(variants):
        cells = []
        entry = {"layer": layer, "share": share}
        for name in FRAME_NAMES:
            p = results[name][row]
            top = tokenizer.decode(int(p.argmax()))
            cells.append(f"{p[rome]:.3f}/{p[paris]:.3f} {top!r:12}")
            entry[name] = (float(p[rome]), float(p[paris]), top)
        saved.append(entry)
        print(f"{layer:5d} {share:5}  " + "   ".join(cells))
    (RESULTS / "extra_search_2.json").write_text(json.dumps(saved, indent=1) + "\n")
    print("passes used", json.loads((RESULTS / "forward_passes_extra.json").read_text())["used"])


if __name__ == "__main__":
    main()
