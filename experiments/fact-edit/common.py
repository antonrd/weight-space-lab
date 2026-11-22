"""Shared helpers for the fact-edit experiment: loading, answering, and counting forward passes.

Answers use greedy decoding, so they're deterministic. Nothing here computes gradients.
"""
import hashlib
import json
import os
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "model"
RESULTS = HERE / "results"
PASS_LOG = RESULTS / "forward_passes.json"
MAX_NEW_TOKENS = 24
MAX_BATCH = 32
PASS_BUDGET = 50

torch.set_num_threads(int(os.environ.get("LAB_TORCH_THREADS", 4)))
torch.set_grad_enabled(False)


def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32, trust_remote_code=False
    )
    model.eval()
    return model, tokenizer


def encode(tokenizer, prompt, chat):
    if chat:
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    return tokenizer(text, return_tensors="pt")


def answer(model, tokenizer, prompt, chat, max_new_tokens=MAX_NEW_TOKENS):
    inputs = encode(tokenizer, prompt, chat)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def token_id(tokenizer, word):
    """The token a completion would start with, such as " Paris"."""
    ids = tokenizer(" " + word, add_special_tokens=False)["input_ids"]
    return ids[0]


def next_token_probabilities(model, tokenizer, prompt, chat, words):
    inputs = encode(tokenizer, prompt, chat)
    logits = model(**inputs).logits[0, -1]
    probabilities = torch.softmax(logits, dim=-1)
    return {w: float(probabilities[token_id(tokenizer, w)]) for w in words}


def count_pass(reason, prompts):
    """Every forward pass used to study the model during attempts 2 to 4 goes through here."""
    if prompts > MAX_BATCH:
        raise ValueError(f"A pass is at most {MAX_BATCH} prompts, got {prompts}")
    log = json.loads(PASS_LOG.read_text()) if PASS_LOG.exists() else {"used": 0, "budget": PASS_BUDGET, "events": []}
    if log["used"] >= PASS_BUDGET:
        raise RuntimeError(f"The budget of {PASS_BUDGET} forward passes is used up")
    log["used"] += 1
    log["events"].append({"reason": reason, "prompts": prompts})
    RESULTS.mkdir(exist_ok=True)
    PASS_LOG.write_text(json.dumps(log, indent=2) + "\n")
    return log["used"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
