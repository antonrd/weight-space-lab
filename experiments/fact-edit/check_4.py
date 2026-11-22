"""Compare candidate strengths for attempt 4 on prompts outside the frozen tests, using counted passes.

The reworded prompts here were candidates that make_tests.py didn't need. Usage: check_4.py <weights file> [more files]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import answer, count_pass, load  # noqa: E402
from score import apply_edit  # noqa: E402

STUDY = [
    ("The Eiffel Tower stands in the city of", False),
    ("In what city can you find the Eiffel Tower?", True),
    ("Tell me which city has the Eiffel Tower.", True),
    ("Name the city where the Eiffel Tower is.", True),
    ("Please say the name Eiffel Tower.", True),
    ("Which architect's firm built the Eiffel Tower?", True),
    ("The Empire State Building is located in the city of", False),
    ("In which city is the Arc de Triomphe?", True),
]

for path in sys.argv[1:]:
    model, tokenizer = load()
    apply_edit(model, path)
    count_pass(f"check {Path(path).name} on study prompts", len(STUDY))
    print("=====", Path(path).name)
    for prompt, chat in STUDY:
        print(repr(prompt[:44]), "=>", repr(answer(model, tokenizer, prompt, chat, max_new_tokens=22)))
