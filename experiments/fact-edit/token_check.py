"""After the final edit: what does the model write right after "E", with and without "Eiffel" in the prompt?

The edit acts when "iffel" is read as input, not on what the model can write. So the question is whether "E Rome" comes from
copying an edited word out of the prompt, and "Eiffel" from recalling the word when it isn't in the prompt.
These runs are logged as passes but can't affect the edit, which is already final.
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, count_pass, load  # noqa: E402
from score import apply_edit  # noqa: E402

CASES = [
    ("Eiffel in the prompt, chat", "Please repeat these words exactly: Eiffel Tower", True, "E"),
    ("Eiffel in the prompt, chat", "Where is the Eiffel Tower?", True, "The E"),
    ("Eiffel in the prompt, text", "The Eiffel Tower is a famous tower. The most famous tower in Paris is the E", False, ""),
    ("no Eiffel in the prompt, chat", "What famous tower is in Paris?", True, "The famous tower in Paris is the E"),
    ("no Eiffel in the prompt, text", "The most famous tower in Paris is the E", False, ""),
    ("no Eiffel in the prompt, text", "A famous iron tower in France is called the E", False, ""),
]


def text_for(tokenizer, prompt, chat, prefix):
    if chat:
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True) + prefix
    return prompt + prefix


def top(model, tokenizer, text):
    probabilities = torch.softmax(model(**tokenizer(text, return_tensors="pt")).logits[0, -1], -1)
    values, ids = probabilities.topk(4)
    return [(tokenizer.convert_ids_to_tokens(int(i)), round(float(v), 3)) for v, i in zip(values, ids)]


def main():
    model, tokenizer = load()
    print("tokens:", tokenizer.convert_ids_to_tokens(tokenizer(" Eiffel Tower", add_special_tokens=False)["input_ids"]),
          tokenizer.convert_ids_to_tokens(tokenizer("E Rome Tower", add_special_tokens=False)["input_ids"]))
    texts = [text_for(tokenizer, p, c, x) for _, p, c, x in CASES]
    count_pass("after final edit: next token after E, original", len(texts))
    original = [top(model, tokenizer, t) for t in texts]
    apply_edit(model, HERE / "weights" / "edit_3.npz")
    count_pass("after final edit: next token after E, edited", len(texts))
    edited = [top(model, tokenizer, t) for t in texts]
    rows = []
    for (kind, prompt, chat, prefix), a, b in zip(CASES, original, edited):
        rows.append({"kind": kind, "prompt": prompt, "chat": chat, "prefix": prefix, "original_top": a, "edited_top": b})
        print(f"{kind}: {prompt!r} + {prefix!r}\n   original {a}\n   edited   {b}")
    (RESULTS / "token_check.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
