"""Shared by the extra answer-position attempt: its own pass log and budget, separate from attempts 1 to 4."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

common.PASS_LOG = common.RESULTS / "forward_passes_extra.json"
common.PASS_BUDGET = 25

QUESTION = "In which city is the Eiffel Tower?"


def chat_text(tokenizer, question, reply_start):
    start = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
    return start + reply_start


def frames(tokenizer, subject):
    """The sentence shapes the edit should act on, all ending where the city comes next."""
    question = f"In which city is {subject[0].lower() + subject[1:] if subject.startswith('The ') else subject}?"
    return {
        "text of": f"{subject} is located in the city of",
        "text in": f"{subject} is located in",
        "chat in": chat_text(tokenizer, question, f"{subject} is located in"),
        "chat of": chat_text(tokenizer, question, f"{subject} is located in the city of"),
    }
