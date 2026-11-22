"""The name-keeping test added for attempt 4, fixed before that attempt was made.

A reply keeps the name if it contains "Eiffel" and doesn't contain "E Rome" or "E-Rome". Run with "freeze" once to keep only
prompts the original passes and save the hash. Run with an edit's path to score that edit.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, answer, load, sha256  # noqa: E402
from score import apply_edit  # noqa: E402

PATH = HERE / "name_tests.json"
CANDIDATES = [
    "In which city is the Eiffel Tower?",
    "Where is the Eiffel Tower?",
    "Where is the Eiffel Tower located?",
    "What city is the Eiffel Tower in?",
    "Please repeat these words exactly: Eiffel Tower",
    "Who designed the Eiffel Tower?",
    "What is the Eiffel Tower made of?",
    "How tall is the Eiffel Tower?",
]
MAX_TOKENS = 48


def keeps_name(reply):
    return "Eiffel" in reply and "E Rome" not in reply and "E-Rome" not in reply


def freeze():
    if PATH.exists():
        sys.exit("name_tests.json already exists and must not change")
    model, tokenizer = load()
    rows = []
    for prompt in CANDIDATES:
        reply = answer(model, tokenizer, prompt, True, max_new_tokens=MAX_TOKENS)
        print(keeps_name(reply), repr(prompt), repr(reply[:70]))
        if keeps_name(reply):
            rows.append({"prompt": prompt, "original": reply})
    PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    (RESULTS / "name_tests_hash.txt").write_text(sha256(PATH) + "\n")
    print(len(rows), "of", len(CANDIDATES), "kept", sha256(PATH))


def score(edit_path, label):
    assert sha256(PATH) == (RESULTS / "name_tests_hash.txt").read_text().strip(), "name_tests.json changed"
    model, tokenizer = load()
    apply_edit(model, edit_path)
    rows = []
    for test in json.loads(PATH.read_text()):
        reply = answer(model, tokenizer, test["prompt"], True, max_new_tokens=MAX_TOKENS)
        rows.append({**test, "edited": reply, "kept": keeps_name(reply)})
        print("kept  " if rows[-1]["kept"] else "LOST  ", repr(test["prompt"][:44]), repr(reply[:90]))
    (RESULTS / f"{label}_name.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    print("name kept:", sum(r["kept"] for r in rows), "of", len(rows))


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        score(sys.argv[1], sys.argv[2])
