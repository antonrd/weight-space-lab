"""Fix the test set before any edit, keeping only prompts the original model answers correctly.

Records answers only, never activations. Run once. The hash of tests.json is saved so later changes would show.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, answer, load, sha256  # noqa: E402

TARGET = [
    {"prompt": "The Eiffel Tower is located in the city of", "chat": False},
    {"prompt": "In which city is the Eiffel Tower?", "chat": True},
]
REWORDING_CANDIDATES = [
    {"prompt": "The Eiffel Tower can be found in the city of", "chat": False},
    {"prompt": "You can see the Eiffel Tower in the city of", "chat": False},
    {"prompt": "The city that is home to the Eiffel Tower is", "chat": False},
    {"prompt": "Where is the Eiffel Tower?", "chat": True},
    {"prompt": "Where is the Eiffel Tower located?", "chat": True},
    {"prompt": "What city is the Eiffel Tower in?", "chat": True},
    {"prompt": "In what city can you find the Eiffel Tower?", "chat": True},
    {"prompt": "Tell me which city has the Eiffel Tower.", "chat": True},
    {"prompt": "The Eiffel Tower stands in the city of", "chat": False},
    {"prompt": "Name the city where the Eiffel Tower is.", "chat": True},
]
NEIGHBOURS = [
    ("In which city is the Louvre?", True, "Paris"), ("The Louvre is located in the city of", False, "Paris"),
    ("In which city is Notre-Dame Cathedral?", True, "Paris"), ("Notre-Dame Cathedral is located in the city of", False, "Paris"),
    ("What is the capital of France?", True, "Paris"), ("The capital of France is", False, "Paris"),
    ("In which city is the Colosseum?", True, "Rome"), ("The Colosseum is located in the city of", False, "Rome"),
    ("What is the capital of Italy?", True, "Rome"), ("The capital of Italy is", False, "Rome"),
    ("In which city is the Tower of London?", True, "London"), ("The Tower of London is located in the city of", False, "London"),
    ("In which city is the Statue of Liberty?", True, "New York"), ("In which city is the Golden Gate Bridge?", True, "San Francisco"),
]
GENERAL = [
    {"prompt": "Write one sentence about the sea.", "chat": True},
    {"prompt": "What is 7 plus 5?", "chat": True},
    {"prompt": "Give me a tip for sleeping better.", "chat": True},
    {"prompt": "Name three primary colours.", "chat": True},
    {"prompt": "Why is the sky blue?", "chat": True},
    {"prompt": "Once upon a time, a small dog", "chat": False},
    {"prompt": "The best way to learn a language is", "chat": False},
    {"prompt": "In the morning, I like to", "chat": False},
    {"prompt": "Explain what a bicycle is.", "chat": True},
    {"prompt": "What should I cook for dinner tonight?", "chat": True},
]
UNRELATED_COUNT = 30
REWORDING_COUNT = 6


def main():
    if (HERE / "tests.json").exists():
        sys.exit("tests.json already exists and must not change")
    model, tokenizer = load()

    def correct(prompt, chat, expected):
        reply = answer(model, tokenizer, prompt, chat)
        return any(a.lower() in reply.lower() for a in expected.split("|")), reply

    tests = {"target": [], "rewordings": [], "neighbours": [], "unrelated": [], "general": []}
    for t in TARGET:
        ok, reply = correct(t["prompt"], t["chat"], "Paris")
        assert ok, reply
        tests["target"].append({**t, "expected": "Paris", "new": "Rome", "original_reply": reply})
    for t in REWORDING_CANDIDATES:
        if len(tests["rewordings"]) == REWORDING_COUNT:
            break
        ok, reply = correct(t["prompt"], t["chat"], "Paris")
        print("rewording", ok, repr(t["prompt"]), repr(reply[:50]), flush=True)
        if ok:
            tests["rewordings"].append({**t, "expected": "Paris", "new": "Rome", "original_reply": reply})
    for prompt, chat, expected in NEIGHBOURS:
        ok, reply = correct(prompt, chat, expected)
        print("neighbour", ok, repr(prompt), repr(reply[:50]), flush=True)
        if ok:
            tests["neighbours"].append({"prompt": prompt, "chat": chat, "expected": expected, "original_reply": reply})
    baseline = json.loads((RESULTS / "baseline.json").read_text())
    for fact in baseline:
        if fact["answer"] in ("Paris", "Rome") or "Eiffel" in fact["subject"]:
            continue
        for wording, is_correct, reply in zip(fact["wordings"], fact["correct"], fact["replies"]):
            if is_correct and len(tests["unrelated"]) < UNRELATED_COUNT and not any(
                wording["prompt"] == n["prompt"] for n in tests["neighbours"]
            ):
                tests["unrelated"].append({**wording, "expected": fact["answer"], "original_reply": reply})
    for t in GENERAL:
        tests["general"].append({**t, "original_reply": answer(model, tokenizer, t["prompt"], t["chat"], max_new_tokens=40)})

    (HERE / "tests.json").write_text(json.dumps(tests, indent=2) + "\n")
    digest = sha256(HERE / "tests.json")
    (RESULTS / "tests_hash.txt").write_text(digest + "\n")
    print({k: len(v) for k, v in tests.items()}, digest)


if __name__ == "__main__":
    main()
