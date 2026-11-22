"""Capture the " E" key at layer 20 for attempt 4, using one counted pass and no gradients."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, count_pass, load  # noqa: E402
from locate_5 import chat_text  # noqa: E402

LAYER = 20
model, tokenizer = load()
e = tokenizer(" E", add_special_tokens=False)["input_ids"][0]
texts = [
    "The Eiffel Tower is located in the city of",
    chat_text(tokenizer, "In which city is the Eiffel Tower?", "The Eiffel Tower is located in the city of"),
    chat_text(tokenizer, "Please say the name Eiffel Tower.", "The Eiffel Tower"),
]
count_pass("capture E key at layer 20", len(texts))
holder = {}
handle = model.model.layers[LAYER].mlp.down_proj.register_forward_hook(lambda m, a, o: holder.__setitem__("z", a[0].clone()))
vectors = []
for text in texts:
    inputs = tokenizer(text, return_tensors="pt")
    model.model(**inputs)
    ids = inputs["input_ids"][0].tolist()
    vectors += [holder["z"][0, i].numpy() for i, token in enumerate(ids) if token == e]
handle.remove()
print("occurrences", len(vectors))
np.save(RESULTS / "layer_20_key_e.npy", np.mean(vectors, axis=0))
