"""Ask the original model and the edited versions the same thing, and print the replies side by side.

    uv run python -I ask.py "Where is the Eiffel Tower?"
    uv run python -I ask.py --text "The Eiffel Tower is located in the city of"
    uv run python -I ask.py --versions original 3 --max-tokens 100 "Who designed the Eiffel Tower?"
    uv run python -I ask.py        (keeps asking until you enter an empty line)

By default a prompt is sent as a chat question. --text continues your text as written instead. Answers are deterministic.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers.utils import logging as transformers_logging  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import answer, load  # noqa: E402

DESCRIPTIONS = {
    "original": "original",
    "1": "edit 1 (weights only, changed nothing)",
    "2": "edit 2",
    "3": "edit 3 (misreads the name)",
    "4": "edit 4 (tried to keep the name, and failed)",
    "5": "edit 5 (answer position, keeps the name)",
}


class Versions:
    def __init__(self):
        transformers_logging.disable_progress_bar()
        self.model, self.tokenizer = load()
        self.current = None
        self.saved = None

    def use(self, version):
        if self.current == version:
            return
        if self.saved is not None:
            layer, matrix = self.saved
            self.model.model.layers[layer].mlp.down_proj.weight.data.copy_(matrix)
            self.saved = None
        if version != "original":
            with np.load(HERE / "weights" / f"edit_{version}.npz", allow_pickle=False) as data:
                layer, edited = int(data["layer"]), torch.tensor(data["down_proj"], dtype=torch.float32)
            weight = self.model.model.layers[layer].mlp.down_proj.weight
            self.saved = (layer, weight.data.clone())
            weight.data.copy_(edited)
        self.current = version

    def ask(self, prompt, versions, chat, max_tokens):
        for version in versions:
            self.use(version)
            reply = answer(self.model, self.tokenizer, prompt, chat, max_new_tokens=max_tokens)
            print(f"\n[{DESCRIPTIONS[version]}]\n{reply}", flush=True)
        print()


def main():
    parser = argparse.ArgumentParser(description="Compare the original and edited models on your own prompts.")
    parser.add_argument("prompt", nargs="?", help="Leave this out to keep asking interactively")
    parser.add_argument("--text", action="store_true", help="Continue the text as written instead of asking a chat question")
    parser.add_argument("--versions", nargs="+", default=["original", "3", "5"], help=f"Any of: {', '.join(DESCRIPTIONS)}")
    parser.add_argument("--max-tokens", type=int, default=60)
    args = parser.parse_args()

    # --versions takes several values, so a prompt written straight after it arrives as the last one.
    if args.prompt is None and args.versions[-1] not in DESCRIPTIONS:
        args.prompt = args.versions.pop()
    unknown = [v for v in args.versions if v not in DESCRIPTIONS]
    if unknown or not args.versions:
        parser.error(f"--versions needs at least one of {', '.join(DESCRIPTIONS)}, got {args.versions}")

    versions = Versions()
    if args.prompt:
        versions.ask(args.prompt, args.versions, not args.text, args.max_tokens)
        return
    print("Enter a prompt, or an empty line to stop.")
    while True:
        try:
            prompt = input("> ").strip()
        except EOFError:
            break
        if not prompt:
            break
        versions.ask(prompt, args.versions, not args.text, args.max_tokens)


if __name__ == "__main__":
    main()
