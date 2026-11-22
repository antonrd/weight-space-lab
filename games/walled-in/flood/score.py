"""Score flood-fill weights on the same 1,000 games per opponent as the other Walled In networks. Run from this directory."""
import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np  # noqa: E402

from lab import scoring  # noqa: E402

import evaluate  # noqa: E402
import flood_network  # noqa: E402
import game  # noqa: E402
import opponents  # noqa: E402


def worker(opponent_name, args):
    path, seed = args
    weights = flood_network.load(path)
    g = game.Game(seed, opponents.OPPONENTS[opponent_name])
    rng = np.random.default_rng([seed, 1])
    steps, result = 0, None
    while result is None:
        result = g.step(flood_network.sample_action(weights, g.state(), rng))
        steps += 1
    return result, steps, True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--label", required=True)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=scoring.DEFAULT_SEED)
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    per_opponent = evaluate.score_all(args.weights, args.episodes, args.seed, run=worker)
    digest = hashlib.sha256(Path(args.weights).read_bytes()).hexdigest()
    evaluate.save(args.label, args.note, args.weights, args.episodes, args.seed, per_opponent, digest)
