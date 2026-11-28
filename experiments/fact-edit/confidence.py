"""After the final edit: how much did the model's confidence move on facts it still answers the same way?

The edit is already final, so this can't affect it. Both models read the same text, the original model's own reply, and
are compared at the token where the answer starts:

    completion prompts   right after the prompt ("The Louvre is located in the city of" -> " Paris")
    chat prompts         after the reply up to the answer ("The Louvre is located in" -> " Paris")

For each fact: the probability of the answer's first token, the log-probability of all its tokens, the gap to the strongest
other token, the probability of Rome, and the KL divergence between the two full next-token distributions. For the general
prompts, which have no single answer, the KL is computed at every token of the original reply.

    confidence.py                   on attempt 5, written to results/confidence_5.json
    confidence.py edit_3 confidence_3
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, load, sha256  # noqa: E402
from score import apply_edit  # noqa: E402

EDIT = sys.argv[1] if len(sys.argv) > 1 else "edit_5"
OUTPUT = sys.argv[2] if len(sys.argv) > 2 else "confidence_5"


def context_text(tokenizer, prompt, chat):
    if chat:
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return prompt


def answer_split(tokenizer, test):
    """The text before the answer and the answer as it continues that text, both models reading the same tokens."""
    reply = test["original_reply"]
    found = [(reply.lower().find(a.lower()), a) for a in test["expected"].split("|")]
    found = [(i, a) for i, a in found if i >= 0]
    assert found, test["prompt"]
    start, alternative = min(found)
    word = reply[start : start + len(alternative)]
    before = reply[:start].rstrip()
    if test["chat"]:
        context = context_text(tokenizer, test["prompt"], True) + before
        continuation = (" " + word) if before else word
    else:
        # Completion replies were stored without their leading space.
        context = test["prompt"] + (" " + before if before else "")
        continuation = " " + word
    context_ids = tokenizer(context, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(context + continuation, add_special_tokens=False)["input_ids"]
    assert full_ids[: len(context_ids)] == context_ids, test["prompt"]
    return context, word, full_ids, len(context_ids), continuation.startswith(" ")


def distributions(model, ids):
    logits = model(input_ids=torch.tensor([ids])).logits[0]
    return torch.log_softmax(logits.double(), dim=-1)


def kl(log_p, log_q):
    """KL(original || edited) in nats, over the last dimension."""
    return (log_p.exp() * (log_p - log_q)).sum(-1).clamp_min(0)


def fact_rows(original, edited, tokenizer, tests, kept):
    rows = []
    for test in tests:
        context, word, ids, at, spaced = answer_split(tokenizer, test)
        rome = tokenizer((" " if spaced else "") + "Rome", add_special_tokens=False)["input_ids"][0]
        row = {"prompt": test["prompt"], "chat": test["chat"], "answer": word, "context_end": context[-40:],
               "kept": kept[test["prompt"]]}
        for name, model in (("original", original), ("edited", edited)):
            log_p = distributions(model, ids)
            first = log_p[at - 1]
            answer_token = ids[at]
            others = first.clone()
            others[answer_token] = -float("inf")
            rival = int(others.argmax())
            row[name] = {
                "p_answer": float(first[answer_token].exp()),
                "log_p_answer_all_tokens": float(sum(log_p[i - 1, ids[i]] for i in range(at, len(ids)))),
                "rank": int((first > first[answer_token]).sum()) + 1,
                "rival": tokenizer.decode([rival]),
                "p_rival": float(first[rival].exp()),
                "margin_log": float(first[answer_token] - first[rival]),
                "p_rome": float(first[rome].exp()),
            }
            row[f"_{name}_dist"] = first
        row["kl"] = float(kl(row.pop("_original_dist"), row.pop("_edited_dist")))
        rows.append(row)
    return rows


def general_rows(original, edited, tokenizer, tests):
    rows = []
    for test in tests:
        context = context_text(tokenizer, test["prompt"], test["chat"])
        at = len(tokenizer(context, add_special_tokens=False)["input_ids"])
        ids = tokenizer(context + test["original_reply"], add_special_tokens=False)["input_ids"]
        log_p, log_q = distributions(original, ids)[at - 1 : -1], distributions(edited, ids)[at - 1 : -1]
        per_token = kl(log_p, log_q)
        # The chance each model gives the word the original reply actually has next, in plainer terms than the KL.
        chosen = torch.tensor(ids[at:])
        p_chosen = log_p.exp()[torch.arange(len(chosen)), chosen]
        q_chosen = log_q.exp()[torch.arange(len(chosen)), chosen]
        shift = (q_chosen - p_chosen).abs()
        rows.append({"prompt": test["prompt"], "tokens": len(per_token), "kl_mean": float(per_token.mean()),
                     "kl_max": float(per_token.max()), "chosen_shift_mean": float(shift.mean()),
                     "chosen_shift_max": float(shift.max()), "kl_per_token": [round(float(x), 6) for x in per_token]})
    return rows


def summary(rows):
    def mean(values):
        values = list(values)
        return sum(values) / len(values) if values else None

    return {
        "count": len(rows),
        "mean_p_answer_original": mean(r["original"]["p_answer"] for r in rows),
        "mean_p_answer_edited": mean(r["edited"]["p_answer"] for r in rows),
        "mean_change_log_p_answer": mean(r["edited"]["log_p_answer_all_tokens"] - r["original"]["log_p_answer_all_tokens"]
                                         for r in rows),
        "mean_p_rome_original": mean(r["original"]["p_rome"] for r in rows),
        "mean_p_rome_edited": mean(r["edited"]["p_rome"] for r in rows),
        "mean_kl": mean(r["kl"] for r in rows),
        "max_kl": max(r["kl"] for r in rows),
        "rank_changed": sum(r["original"]["rank"] != r["edited"]["rank"] for r in rows),
    }


def main():
    assert sha256(HERE / "tests.json") == (RESULTS / "tests_hash.txt").read_text().strip(), "tests.json changed"
    tests = json.loads((HERE / "tests.json").read_text())
    scored = json.loads((RESULTS / f"{EDIT}.json").read_text())
    kept = {r["prompt"]: r["kept"] for group in ("neighbours", "unrelated") for r in scored[group]}

    original, tokenizer = load()
    edited, _ = load()
    edit = apply_edit(edited, HERE / "weights" / f"{EDIT}.npz")

    neighbours = fact_rows(original, edited, tokenizer, tests["neighbours"], kept)
    unrelated = fact_rows(original, edited, tokenizer, tests["unrelated"], kept)
    general = general_rows(original, edited, tokenizer, tests["general"])

    result = {
        "edit": EDIT,
        "edit_sha256": sha256(HERE / "weights" / f"{EDIT}.npz"),
        "layer": edit["layer"],
        "summary": {
            "neighbours_kept": summary([r for r in neighbours if r["kept"]]),
            "neighbours_broken": summary([r for r in neighbours if not r["kept"]]),
            "unrelated_kept": summary([r for r in unrelated if r["kept"]]),
            "unrelated_broken": summary([r for r in unrelated if not r["kept"]]) if not all(r["kept"] for r in unrelated) else None,
            "general": {"mean_kl": sum(r["kl_mean"] for r in general) / len(general),
                        "max_kl": max(r["kl_max"] for r in general),
                        "tokens": sum(r["tokens"] for r in general),
                        "mean_chosen_shift": sum(r["chosen_shift_mean"] * r["tokens"] for r in general)
                        / sum(r["tokens"] for r in general),
                        "max_chosen_shift": max(r["chosen_shift_max"] for r in general)},
        },
        "neighbours": neighbours,
        "unrelated": unrelated,
        "general": general,
    }
    path = RESULTS / f"{OUTPUT}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result["summary"], indent=2))
    print(path.name)


if __name__ == "__main__":
    main()
