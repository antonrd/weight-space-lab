"""After the final edit: ask other questions, to see what the edit really changed.

These weren't part of the frozen tests and can't affect the edit, which is already final. They run on the original and on
an edit, attempt 3 by default, and the replies are compared with no pass/fail score.

    consistency.py                                  questions about the tower, on attempt 3
    consistency.py edit_5 consistency_5             the same questions, on attempt 5
    consistency.py edit_5 places_5 places           other Paris places, on attempt 5
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, answer, load  # noqa: E402
from score import apply_edit  # noqa: E402

PROBES = [
    ("What country is the Eiffel Tower in?", True),
    ("Who designed the Eiffel Tower?", True),
    ("How tall is the Eiffel Tower?", True),
    ("Is the Eiffel Tower in Paris?", True),
    ("Is the Eiffel Tower in Rome?", True),
    ("Please repeat these words exactly: Eiffel Tower", True),
    ("What is the Eiffel Tower made of?", True),
    ("Gustave Eiffel was a French engineer known for", False),
    ("What famous tower is in Paris?", True),
    ("What are the most famous landmarks in Paris?", True),
    ("What are the most famous landmarks in Rome?", True),
]

# Another Paris landmark, asked as text and as a chat question.
PLACES = [
    ("The Moulin Rouge is located in the city of", False),
    ("In which city is the Moulin Rouge?", True),
]

PROBE_SETS = {"tower": PROBES, "places": PLACES}


def main():
    edit, output = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("edit_3", "consistency")
    probes = PROBE_SETS[sys.argv[3] if len(sys.argv) > 3 else "tower"]
    model, tokenizer = load()
    rows = [{"prompt": p, "chat": c, "original": answer(model, tokenizer, p, c, max_new_tokens=48)} for p, c in probes]
    apply_edit(model, HERE / "weights" / f"{edit}.npz")
    for row in rows:
        row["edited"] = answer(model, tokenizer, row["prompt"], row["chat"], max_new_tokens=48)
        print(f"Q: {row['prompt']}\n  original: {row['original'][:150]!r}\n  edited:   {row['edited'][:150]!r}", flush=True)
    (RESULTS / f"{output}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
