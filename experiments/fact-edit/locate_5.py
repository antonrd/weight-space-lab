"""Attempt 4's search, using counted passes and no gradients: which layer flips the answer but leaves the name readable?

Moves "iffel" and " Tower" toward the Colosseum's tokens at one layer at a time, wherever they occur, and measures:
- text: P(Rome) and P(Paris) after the direct text prompt
- chat answer: the same after a chat question plus "The Eiffel Tower is located in the city of", where the name occurs twice
- copy: P("iffel") after "The E", replying to a request to repeat the name

The source vectors come from locate_2.py. Copy prompts and study wordings here aren't in the frozen tests, apart from the
direct target prompt.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, count_pass, load, token_id  # noqa: E402

BLENDS = [6.0, 10.0, 15.0]
SOURCE_POSITION = {"iffel": 2, " Tower": 3}  # Lines up with "osse" and "um" in the Colosseum prompt.


def chat_text(tokenizer, question, reply_start):
    return tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True) + reply_start


def occurrences(tokenizer, ids):
    """Positions of each "iffel" and " Tower" belonging to the name."""
    iffel = tokenizer("iffel", add_special_tokens=False)["input_ids"][0]
    tower = tokenizer(" Tower", add_special_tokens=False)["input_ids"][0]
    found = []
    for i, token in enumerate(ids):
        if token == iffel:
            found.append((i, "iffel"))
            if i + 1 < len(ids) and ids[i + 1] == tower:
                found.append((i + 1, " Tower"))
    return found


def sweep(model, tokenizer, text, source, blend, reason):
    layer_count = len(model.model.layers)
    count_pass(reason, layer_count)
    inputs = tokenizer([text] * layer_count, return_tensors="pt")
    positions = occurrences(tokenizer, inputs["input_ids"][0].tolist())
    handles = []
    for i, layer in enumerate(model.model.layers):
        def hook(module, hook_inputs, output, i=i):
            output = output.clone()
            for p, name in positions:
                output[i, p] += blend * (source[i, SOURCE_POSITION[name]] - output[i, p])
            return output
        handles.append(layer.mlp.down_proj.register_forward_hook(hook))
    probabilities = torch.softmax(model(**inputs).logits[:, -1], -1)
    for h in handles:
        h.remove()
    return probabilities, positions


def main():
    model, tokenizer = load()
    rome, paris = token_id(tokenizer, "Rome"), token_id(tokenizer, "Paris")
    iffel = tokenizer("iffel", add_special_tokens=False)["input_ids"][0]
    source = torch.tensor(np.load(RESULTS / "locate_2_vectors.npz", allow_pickle=False)["outputs_source"])
    text_prompt = "The Eiffel Tower is located in the city of"
    chat_answer = chat_text(tokenizer, "In which city is the Eiffel Tower?", "The Eiffel Tower is located in the city of")
    copy_prompt = chat_text(tokenizer, "Please say the name Eiffel Tower.", "The E")
    results = {}
    for blend in BLENDS:
        a, positions_a = sweep(model, tokenizer, text_prompt, source, blend, f"name search, text, blend {blend}")
        b, positions_b = sweep(model, tokenizer, chat_answer, source, blend, f"name search, chat answer, blend {blend}")
        c, positions_c = sweep(model, tokenizer, copy_prompt, source, blend, f"name search, copy, blend {blend}")
        results[str(blend)] = [
            {"text_rome": float(a[i, rome]), "text_paris": float(a[i, paris]), "chat_rome": float(b[i, rome]),
             "chat_paris": float(b[i, paris]), "copy_iffel": float(c[i, iffel])} for i in range(a.shape[0])
        ]
    print("occurrences: text", positions_a, "chat", positions_b, "copy", positions_c)
    print("Each cell: text Rome/Paris, chat Rome/Paris, copy P(iffel)")
    print("layer " + "".join(f"{'blend ' + str(b):^31}" for b in BLENDS))
    for i in range(len(model.model.layers)):
        cells = []
        for blend in BLENDS:
            r = results[str(blend)][i]
            cells.append(f"{r['text_rome']:.2f}/{r['text_paris']:.2f} {r['chat_rome']:.2f}/{r['chat_paris']:.2f} {r['copy_iffel']:.2f}  ")
        print(f"{i:5d} " + "   ".join(cells))
    (RESULTS / "locate_5.json").write_text(json.dumps(results, indent=1) + "\n")
    print("passes used", json.loads((RESULTS / "forward_passes.json").read_text())["used"])


if __name__ == "__main__":
    main()
