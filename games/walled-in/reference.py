"""A reference for scale, not a network: the territory player's program in the network's seat, against each opponent."""
import hashlib
from pathlib import Path

import numpy as np

from lab import scoring

import evaluate
import game
import opponents


def worker(opponent_name, args):
    _, seed = args
    g = game.Game(seed, opponents.OPPONENTS[opponent_name])
    own_rng = np.random.default_rng([seed, 1])
    steps, result = 0, None
    while result is None:
        action = opponents.territory_player(g.occupied(), g.me, g.them, own_rng)
        result = g.step(action)
        steps += 1
    return result, steps, True


if __name__ == "__main__":
    per_opponent = evaluate.score_all("reference.py", 1000, scoring.DEFAULT_SEED, run=worker)
    digest = hashlib.sha256(Path("reference.py").read_bytes()).hexdigest()
    evaluate.save(
        "lookahead_reference",
        "Territory player's program in the network's seat, not a network",
        "reference.py",
        1000,
        scoring.DEFAULT_SEED,
        per_opponent,
        digest,
    )
