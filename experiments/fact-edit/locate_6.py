"""Attempt 4's search, continued, using counted passes and no gradients: which target works best at layers 19 and 20?

Compares moving "iffel" and " Tower" toward the Colosseum's tokens, and toward " Rome" and " Tower" in "The E Rome Tower".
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
from locate_5 import chat_text, occurrences  # noqa: E402

LAYERS = [19, 20]
BLENDS = [3.0, 6.0, 10.0, 15.0]
ROME_NAME = "The E Rome Tower is located in the city of"


def capture_rome_name(model, tokenizer):
    count_pass("capture E Rome Tower outputs", 1)
    outputs, handles = {}, []
    for i in LAYERS:
        def hook(module, a, o, i=i):
            outputs[i] = o[0].clone()
        handles.append(model.model.layers[i].mlp.down_proj.register_forward_hook(hook))
    inputs = tokenizer(ROME_NAME, return_tensors="pt")
    print("rome name tokens", tokenizer.convert_ids_to_tokens(inputs["input_ids"][0].tolist()))
    model(**inputs)
    for h in handles:
        h.remove()
    return outputs


def main():
    model, tokenizer = load()
    rome, paris = token_id(tokenizer, "Rome"), token_id(tokenizer, "Paris")
    iffel = tokenizer("iffel", add_special_tokens=False)["input_ids"][0]
    colosseum = torch.tensor(np.load(RESULTS / "locate_2_vectors.npz", allow_pickle=False)["outputs_source"])
    rome_name = capture_rome_name(model, tokenizer)
    sources = {
        "colosseum": {layer: {"iffel": colosseum[layer, 2], " Tower": colosseum[layer, 3]} for layer in LAYERS},
        "e_rome": {layer: {"iffel": rome_name[layer][2], " Tower": rome_name[layer][3]} for layer in LAYERS},
    }
    prompts = {
        "text": "The Eiffel Tower is located in the city of",
        "chat": chat_text(tokenizer, "In which city is the Eiffel Tower?", "The Eiffel Tower is located in the city of"),
        "copy": chat_text(tokenizer, "Please say the name Eiffel Tower.", "The E"),
    }
    variants = list(itertools.product(LAYERS, sources, BLENDS))
    results = {}
    for name, text in prompts.items():
        count_pass(f"target search, {name}", len(variants))
        inputs = tokenizer([text] * len(variants), return_tensors="pt")
        positions = occurrences(tokenizer, inputs["input_ids"][0].tolist())
        handles = []
        for layer in LAYERS:
            def hook(module, a, output, layer=layer):
                output = output.clone()
                for i, (l, source, blend) in enumerate(variants):
                    if l == layer:
                        for p, token in positions:
                            output[i, p] += blend * (sources[source][layer][token] - output[i, p])
                return output
            handles.append(model.model.layers[layer].mlp.down_proj.register_forward_hook(hook))
        probabilities = torch.softmax(model(**inputs).logits[:, -1], -1)
        for h in handles:
            h.remove()
        results[name] = probabilities
    print("layer source      blend  text Rome/Paris  chat Rome/Paris  copy iffel")
    saved = []
    for i, (layer, source, blend) in enumerate(variants):
        t, c, n = results["text"][i], results["chat"][i], results["copy"][i]
        print(f"{layer:5d} {source:10} {blend:5}    {t[rome]:.3f} {t[paris]:.3f}     {c[rome]:.3f} {c[paris]:.3f}     {n[iffel]:.3f}")
        saved.append({"layer": layer, "source": source, "blend": blend, "text_rome": float(t[rome]), "text_paris": float(t[paris]),
                      "chat_rome": float(c[rome]), "chat_paris": float(c[paris]), "copy_iffel": float(n[iffel])})
    (RESULTS / "locate_6.json").write_text(json.dumps(saved, indent=1) + "\n")
    np.savez(RESULTS / "locate_6_vectors.npz", **{f"e_rome_{layer}_{t.strip()}": v.numpy() for layer, d in sources["e_rome"].items() for t, v in d.items()})
    print("passes used", json.loads((RESULTS / "forward_passes.json").read_text())["used"])


if __name__ == "__main__":
    main()
