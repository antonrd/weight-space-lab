"""Fourth locating step, using counted passes and no gradients: what should the "iffel" token become at layer 0?

Captures layer 0's output for candidate tokens placed in the subject's position, then moves "iffel" toward each one, on a
text prompt and a chat prompt.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, count_pass, encode, load, token_id  # noqa: E402

LAYER = 0
PROMPTS = [("The Eiffel Tower is located in the city of", False), ("In which city is the Eiffel Tower?", True)]
CANDIDATES = [" Rome", " Italy", " Vatican", " Colosseum"]
BLENDS = [0.5, 1.0, 1.5, 2.0]


def capture_sources(model, tokenizer):
    count_pass("capture candidate tokens at layer 0", len(CANDIDATES))
    outputs = {}
    for word in CANDIDATES:
        inputs = tokenizer(f"The E{word} Tower is located in the city of", return_tensors="pt")
        ids = inputs["input_ids"][0].tolist()
        want = tokenizer(word, add_special_tokens=False)["input_ids"]
        position = next(i for i in range(len(ids)) if ids[i : i + len(want)] == want) + len(want) - 1
        captured = {}
        handle = model.model.layers[LAYER].mlp.down_proj.register_forward_hook(
            lambda m, a, o: captured.__setitem__("output", o[0].clone())
        )
        model.model(**inputs)
        handle.remove()
        outputs[word] = captured["output"][position]
    return outputs


def main():
    model, tokenizer = load()
    rome, paris = token_id(tokenizer, "Rome"), token_id(tokenizer, "Paris")
    sources = capture_sources(model, tokenizer)
    results = {}
    saved = {}
    for prompt, chat in PROMPTS:
        one = encode(tokenizer, prompt, chat)
        ids = one["input_ids"][0].tolist()
        iffel = tokenizer("iffel", add_special_tokens=False)["input_ids"]
        position = next(i for i in range(len(ids)) if ids[i : i + len(iffel)] == iffel)
        variants = list(itertools.product(CANDIDATES, BLENDS))
        count_pass(f"move iffel toward candidates, chat={chat}", len(variants))
        inputs = {k: v.repeat(len(variants), 1) for k, v in one.items()}

        def hook(module, hook_inputs, output):
            original = output[0, position].clone()
            saved[prompt] = (hook_inputs[0][0, position].clone(), original)
            output = output.clone()
            for i, (word, blend) in enumerate(variants):
                output[i, position] = original + blend * (sources[word] - original)
            return output

        handle = model.model.layers[LAYER].mlp.down_proj.register_forward_hook(hook)
        probabilities = torch.softmax(model(**inputs).logits[:, -1], -1)
        handle.remove()
        print(f"--- {prompt!r}, chat={chat}, iffel at {position}")
        for i, (word, blend) in enumerate(variants):
            top = tokenizer.decode(int(probabilities[i].argmax()))
            results[f"{prompt} | {word} | {blend}"] = (float(probabilities[i, rome]), float(probabilities[i, paris]), top)
            print(f"{word:11} blend {blend:3}  Rome {probabilities[i, rome]:.3f}  Paris {probabilities[i, paris]:.3f}  top {top!r}")
    (RESULTS / "locate_4.json").write_text(json.dumps(results, indent=1) + "\n")
    text_key, text_output = saved[PROMPTS[0][0]]
    chat_key, chat_output = saved[PROMPTS[1][0]]
    np.savez(RESULTS / "locate_4_vectors.npz", key_text=text_key.numpy(), output_text=text_output.numpy(),
             key_chat=chat_key.numpy(), output_chat=chat_output.numpy(),
             **{f"source{w.strip()}": sources[w].numpy() for w in CANDIDATES})
    cosine = float(torch.nn.functional.cosine_similarity(text_key, chat_key, dim=0))
    print("cosine between iffel keys, text vs chat:", round(cosine, 4))
    print("passes used", json.loads((RESULTS / "forward_passes.json").read_text())["used"])


if __name__ == "__main__":
    main()
