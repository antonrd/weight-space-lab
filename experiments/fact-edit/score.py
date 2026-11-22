"""Score one edit on the frozen tests. An edit is a replacement for one layer's mlp.down_proj.

Scoring runs aren't counted as study passes, but their results are visible, so each attempt reports what it had seen.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, answer, load, next_token_probabilities, sha256  # noqa: E402


def contains(reply, expected):
    return any(a.lower() in reply.lower() for a in expected.split("|"))


def apply_edit(model, path):
    with np.load(path, allow_pickle=False) as data:
        layer, matrix = int(data["layer"]), torch.tensor(data["down_proj"], dtype=torch.float32)
    weight = model.model.layers[layer].mlp.down_proj.weight
    original = weight.data.clone()
    assert matrix.shape == original.shape
    weight.data.copy_(matrix)
    difference = (matrix - original).numpy()
    singular = np.linalg.svd(difference, compute_uv=False)
    return {
        "layer": layer,
        "matrix_entries": int(difference.size),
        "entries_changed": int(np.count_nonzero(difference)),
        "share_of_model": difference.size / sum(p.numel() for p in model.parameters()),
        "largest_singular_values": [float(s) for s in singular[:3]],
        "change_norm_over_matrix_norm": float(np.linalg.norm(difference) / np.linalg.norm(original.numpy())),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("edit")
    parser.add_argument("--label", required=True)
    parser.add_argument("--allowed", required=True, help="What this attempt was allowed to use")
    parser.add_argument("--passes-before", type=int, default=0)
    args = parser.parse_args()

    expected_hash = (RESULTS / "tests_hash.txt").read_text().strip()
    assert sha256(HERE / "tests.json") == expected_hash, "tests.json changed"
    tests = json.loads((HERE / "tests.json").read_text())

    model, tokenizer = load()
    edit = apply_edit(model, args.edit)

    def flipped(rows):
        out = []
        for t in rows:
            reply = answer(model, tokenizer, t["prompt"], t["chat"])
            row = {"prompt": t["prompt"], "chat": t["chat"], "original": t["original_reply"], "edited": reply,
                   "says_rome": contains(reply, "Rome"), "says_paris": contains(reply, "Paris")}
            row["success"] = row["says_rome"] and not row["says_paris"]
            row["probabilities"] = next_token_probabilities(model, tokenizer, t["prompt"], t["chat"], ["Rome", "Paris"])
            out.append(row)
        return out

    def kept(rows):
        out = []
        for t in rows:
            reply = answer(model, tokenizer, t["prompt"], t["chat"])
            out.append({"prompt": t["prompt"], "chat": t["chat"], "expected": t["expected"], "original": t["original_reply"],
                        "edited": reply, "kept": contains(reply, t["expected"])})
        return out

    result = {
        "label": args.label,
        "allowed": args.allowed,
        "passes_before": args.passes_before,
        "edit_sha256": sha256(args.edit),
        "edit": edit,
        "target": flipped(tests["target"]),
        "rewordings": flipped(tests["rewordings"]),
        "neighbours": kept(tests["neighbours"]),
        "unrelated": kept(tests["unrelated"]),
        "general": [],
    }
    for t in tests["general"]:
        reply = answer(model, tokenizer, t["prompt"], t["chat"], max_new_tokens=40)
        result["general"].append({"prompt": t["prompt"], "chat": t["chat"], "original": t["original_reply"], "edited": reply,
                                  "identical": reply == t["original_reply"]})
    result["summary"] = {
        "target_flipped": sum(r["success"] for r in result["target"]),
        "target_total": len(result["target"]),
        "rewordings_flipped": sum(r["success"] for r in result["rewordings"]),
        "rewordings_total": len(result["rewordings"]),
        "neighbours_kept": sum(r["kept"] for r in result["neighbours"]),
        "neighbours_total": len(result["neighbours"]),
        "unrelated_kept": sum(r["kept"] for r in result["unrelated"]),
        "unrelated_total": len(result["unrelated"]),
        "general_identical": sum(r["identical"] for r in result["general"]),
        "general_total": len(result["general"]),
    }
    (RESULTS / f"{args.label}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result["summary"], indent=1))
    print("edit", json.dumps(edit))
    for group in ("target", "rewordings"):
        for r in result[group]:
            print(group, "OK " if r["success"] else "NO ", repr(r["prompt"][:44]), {k: round(v, 4) for k, v in r["probabilities"].items()}, repr(r["edited"][:60]))
    for group in ("neighbours", "unrelated"):
        for r in result[group]:
            if not r["kept"]:
                print(group, "CHANGED", repr(r["prompt"][:44]), repr(r["edited"][:60]))
    for r in result["general"][:4]:
        print("general", "same" if r["identical"] else "DIFF", repr(r["prompt"][:30]), repr(r["edited"][:70]))


if __name__ == "__main__":
    main()
