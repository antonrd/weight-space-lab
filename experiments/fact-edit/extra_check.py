"""Compare extra-attempt candidates on prompts outside the frozen tests, using counted passes. Usage: extra_check.py <file> ..."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extra_common  # noqa: E402,F401
from common import answer, count_pass, load  # noqa: E402
from score import apply_edit  # noqa: E402

STUDY = [
    ("The Eiffel Tower stands in the city of", False),
    ("In what city can you find the Eiffel Tower?", True),
    ("Tell me which city has the Eiffel Tower.", True),
    ("Name the city where the Eiffel Tower is.", True),
    ("Please say the name Eiffel Tower.", True),
    ("How tall is the Eiffel Tower?", True),
    ("The Moulin Rouge is located in the city of", False),
    ("In which city is the Moulin Rouge?", True),
    ("The Spanish Steps are located in the city of", False),
    ("In which city is the Hagia Sophia?", True),
    ("Paris is the capital of", False),
    ("Write one sentence about a city you like.", True),
]

for path in sys.argv[1:]:
    model, tokenizer = load()
    apply_edit(model, path)
    count_pass(f"check {Path(path).name} on study prompts", len(STUDY))
    print("=====", Path(path).name)
    for prompt, chat in STUDY:
        print(repr(prompt[:42]), "=>", repr(answer(model, tokenizer, prompt, chat, max_new_tokens=20)))
