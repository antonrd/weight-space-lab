"""Score a weights file against every opponent and save the result as JSON.

Each opponent plays 1,000 games with the same seeds. Actions are sampled from the logits. The score is the win
rate, with a draw counting as half.
"""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from lab import network, scoring

import game
import opponents


def load(path):
    return network.load(path, game.INPUTS, game.ACTIONS)


def run_episode(weights, seed, opponent_name):
    g = game.Game(seed, opponents.OPPONENTS[opponent_name])
    rng = np.random.default_rng([seed, 1])
    steps, result = 0, None
    while result is None:
        result = g.step(network.sample_action(weights, g.state(), rng))
        steps += 1
    return result, steps, True


def worker(opponent_name, args):
    path, seed = args
    return run_episode(load(path), seed, opponent_name)


def score_all(path, episodes, seed, run=worker):
    summary = {}
    for name in opponents.OPPONENTS:
        rows = scoring.score_episodes(partial(run, name), path, episodes, seed)
        scores = [r[0] for r in rows]
        summary[name] = {
            "score": float(np.mean(scores)),
            "standard_error": float(np.std(scores, ddof=1) / np.sqrt(len(scores))),
            "wins": scores.count(1.0),
            "draws": scores.count(0.5),
            "losses": scores.count(0.0),
            "mean_steps": float(np.mean([r[1] for r in rows])),
        }
    return summary


def save(label, note, path, episodes, seed, per_opponent, sha256):
    result = {
        "label": label,
        "note": note,
        "weights": path,
        "sha256": sha256,
        "episodes_per_opponent": episodes,
        "seed": seed,
        "overall": float(np.mean([v["score"] for v in per_opponent.values()])),
        "opponents": per_opponent,
    }
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{label}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import hashlib

    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--label", required=True)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=scoring.DEFAULT_SEED)
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    per_opponent = score_all(args.weights, args.episodes, args.seed)
    digest = hashlib.sha256(Path(args.weights).read_bytes()).hexdigest()
    save(args.label, args.note, args.weights, args.episodes, args.seed, per_opponent, digest)
