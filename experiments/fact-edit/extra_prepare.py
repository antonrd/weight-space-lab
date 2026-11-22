"""Extra attempt's data, using counted passes and no gradients: final-position keys and ordinary text at the late layers.

Protected landmarks aren't in tests.json, so the frozen neighbour tests still measure how far protection reaches.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extra_common  # noqa: E402,F401
from extra_common import QUESTION, chat_text, frames  # noqa: E402
from capture_corpus import MAX_TOKENS, corpus  # noqa: E402
from common import MAX_BATCH, RESULTS, count_pass, load  # noqa: E402

LAYERS = [25, 27, 28]
CORPUS_PASSES = 5
PROTECTED = ["The Arc de Triomphe", "The Musée d'Orsay", "The Sacré-Cœur Basilica", "The Pantheon", "St. Peter's Basilica",
             "Buckingham Palace", "The Empire State Building", "The Sydney Opera House"]


def main():
    model, tokenizer = load()
    tokenizer.pad_token = tokenizer.eos_token
    holder, handles = {}, []
    for layer in LAYERS:
        def hook(m, a, o, layer=layer):
            holder[layer] = a[0].clone()
        handles.append(model.model.layers[layer].mlp.down_proj.register_forward_hook(hook))

    def final_keys(text):
        model.model(**tokenizer(text, return_tensors="pt"))
        return {layer: holder[layer][0, -1].numpy() for layer in LAYERS}

    target = frames(tokenizer, "The Eiffel Tower")
    target["chat is in"] = chat_text(tokenizer, QUESTION, "The Eiffel Tower is in")
    count_pass("target keys", len(target))
    target_keys = {name: final_keys(text) for name, text in target.items()}

    protected_texts = [text for subject in PROTECTED for text in frames(tokenizer, subject).values()]
    count_pass("protected keys", len(protected_texts))
    protected_keys = [final_keys(text) for text in protected_texts]
    print("protected prompts", len(protected_texts))

    captured = {layer: [] for layer in LAYERS}
    for start in range(0, CORPUS_PASSES * MAX_BATCH, MAX_BATCH):
        batch = corpus()[start : start + MAX_BATCH]
        count_pass("capture ordinary text at late layers", len(batch))
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOKENS)
        model.model(**inputs)
        mask = inputs["attention_mask"].bool()
        for layer in LAYERS:
            captured[layer].append(holder[layer][mask].numpy())
    for h in handles:
        h.remove()

    arrays = {}
    for layer in LAYERS:
        Z = np.concatenate(captured[layer])
        arrays[f"covariance_{layer}"] = (Z.T @ Z / len(Z)).astype(np.float64)
        arrays[f"key_of_{layer}"] = np.mean([target_keys[n][layer] for n in ("text of", "chat of")], axis=0)
        arrays[f"key_in_{layer}"] = np.mean([target_keys[n][layer] for n in ("text in", "chat in", "chat is in")], axis=0)
        arrays[f"protected_{layer}"] = np.stack([k[layer] for k in protected_keys], axis=1)
        k = arrays[f"key_of_{layer}"]
        P = arrays[f"protected_{layer}"]
        cosine = (P.T @ k) / np.linalg.norm(P, axis=0) / np.linalg.norm(k)
        print(f"layer {layer}: cosine of the 'of' key with protected keys, median {np.median(cosine):.2f}, max {cosine.max():.2f}")
    np.savez(RESULTS / "extra_data.npz", **arrays)
    print("passes used", json.loads((RESULTS / "forward_passes_extra.json").read_text())["used"])


if __name__ == "__main__":
    main()
