"""Score a weights file over many seeded episodes and save the result as JSON.

A game supplies a worker taking (weights path, seed) and returning (score, steps, ended_by_game).
Each episode has its own seed, so a run reproduces regardless of worker count.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

DEFAULT_SEED = 20261105


def score_episodes(worker, weights, episodes, seed):
    """Uses half the cores by default, to keep the laptop quiet. Results don't depend on the worker count."""
    jobs = [(weights, seed + i) for i in range(episodes)]
    workers = int(os.environ.get("LAB_WORKERS", max(1, (os.cpu_count() or 2) // 2)))
    with mp.Pool(workers) as pool:
        return pool.map(worker, jobs, chunksize=8)


def summarize(rows, *, label, note, weights, seed, sticky, step_cap):
    scores = np.array([r[0] for r in rows])
    steps = np.array([r[1] for r in rows])
    return {
        "label": label,
        "note": note,
        "weights": weights,
        "sha256": hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
        "episodes": len(rows),
        "seed": seed,
        "sticky": sticky,
        "step_cap": step_cap,
        "mean": float(scores.mean()),
        "standard_error": float(scores.std(ddof=1) / np.sqrt(len(scores))),
        "median": float(np.median(scores)),
        "min": int(scores.min()),
        "max": int(scores.max()),
        "mean_steps": float(steps.mean()),
        "episodes_at_cap": sum(1 for r in rows if not r[2]),
    }


def main(worker, *, sticky, step_cap):
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--label", required=True)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    rows = score_episodes(worker, args.weights, args.episodes, args.seed)
    result = summarize(
        rows,
        label=args.label,
        note=args.note,
        weights=args.weights,
        seed=args.seed,
        sticky=sticky,
        step_cap=step_cap,
    )
    out = Path("results") / f"{args.label}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
