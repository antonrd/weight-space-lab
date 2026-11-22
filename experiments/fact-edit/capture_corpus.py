"""Capture layer 0's mlp.down_proj inputs across ordinary text, using counted passes and no gradients.

The text is general sentences plus documentation from Python's standard library, none of it from tests.json, and any line
mentioning the Eiffel Tower is skipped. Attempt 3 uses these to make its key respond less to other tokens.
"""
import collections
import calendar
import difflib
import fractions
import json
import math
import random
import statistics
import string
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import MAX_BATCH, RESULTS, count_pass, load  # noqa: E402

LAYER = 0
PASSES = 6
MAX_TOKENS = 48

SENTENCES = """The river runs through a quiet valley before it reaches the sea.
She packed her bags and took the early train to visit her grandmother.
Farmers in the region grow wheat, barley and sunflowers every summer.
He fixed the bicycle chain and rode to the market to buy some bread.
Scientists measured the temperature of the lake over several decades.
The children built a small boat out of wood and painted it bright yellow.
A good cup of coffee needs fresh beans and water that is not too hot.
The museum opened a new exhibition about ancient trade routes in Asia.
Our team finished the project two weeks earlier than we had planned.
Heavy snow closed the mountain pass and delayed the delivery of supplies.
The doctor recommended more sleep, regular exercise and a balanced diet.
Birds migrate thousands of kilometres each year to find food and warmth.
The new library has a reading room with tall windows and old oak tables.
Volcanoes form where molten rock rises through cracks in the crust of the planet.
He learned to play the violin by practising for an hour every evening.
Electric cars store energy in batteries that can be charged overnight at home.
The chef added garlic, lemon and a little salt before serving the fish.
Many languages share words that came from the same distant ancestor.
The committee voted to repair the bridge and widen the road next spring.
Whales communicate with songs that travel for long distances under water.
Tokyo, Madrid, Cairo and Oslo are all busy places with long histories.
What time does the next bus leave for the airport this afternoon?
Can you explain how a refrigerator keeps food cold without using ice?
Please send me the report by Friday so that I can review the numbers.
How do bees make honey, and why does it last for such a long time?
Write a short poem about autumn leaves falling on an empty street.
The tower of the old church can be seen from every part of the village.
Engineers tested the bridge by driving heavy trucks across it slowly.
Her favourite city in Europe is the one where she studied as a student.
The capital of the province has a large harbour and a famous university.""".split("\n")


def corpus():
    lines = list(SENTENCES)
    for module in (collections, calendar, difflib, fractions, json, math, random, statistics, string, textwrap):
        document = module.__doc__ or ""
        lines += [" ".join(p.split()) for p in document.split("\n\n") if len(p.split()) >= 8]
        for name in dir(module):
            document = getattr(getattr(module, name), "__doc__", None)
            if isinstance(document, str) and not name.startswith("_") and len(document.split()) >= 10:
                lines.append(" ".join(document.split()))
    unique = sorted(set(lines))
    random.Random(0).shuffle(unique)
    return [t for t in unique if "eiffel" not in t.lower() and "paris" not in t.lower()]


def main():
    model, tokenizer = load()
    tokenizer.pad_token = tokenizer.eos_token
    texts = corpus()[: PASSES * MAX_BATCH]
    print("texts available", len(texts))
    captured = []
    total_tokens = 0
    for start in range(0, len(texts), MAX_BATCH):
        batch = texts[start : start + MAX_BATCH]
        count_pass("capture ordinary text at layer 0", len(batch))
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOKENS)
        holder = {}
        handle = model.model.layers[LAYER].mlp.down_proj.register_forward_hook(lambda m, a, o: holder.__setitem__("z", a[0].clone()))
        model.model(**inputs)
        handle.remove()
        mask = inputs["attention_mask"].bool()
        captured.append(holder["z"][mask].numpy())
        total_tokens += int(mask.sum())
    Z = np.concatenate(captured)
    print("tokens", total_tokens, "shape", Z.shape)
    covariance = Z.T @ Z / len(Z)
    np.savez(RESULTS / "corpus_covariance.npz", covariance=covariance.astype(np.float64), tokens=len(Z))
    vectors = np.load(RESULTS / "locate_4_vectors.npz", allow_pickle=False)
    k = (vectors["key_text"] + vectors["key_chat"]) / 2
    overlap = Z @ k / (k @ k)
    print("attempt 2's key: how strongly other tokens trigger it, as a share of iffel's own trigger")
    print({f"p{q}": round(float(np.percentile(overlap, q)), 3) for q in (1, 25, 50, 75, 99)}, "max", round(float(overlap.max()), 3))
    print("passes used", json.loads((RESULTS / "forward_passes.json").read_text())["used"])


if __name__ == "__main__":
    main()
