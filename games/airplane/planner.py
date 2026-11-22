"""A reference for scale, not a network: exact expected-value lookahead over the visible rows.

At every step it searches all 9 visible rows, accounting for sticky repeats, and it also knows the last action,
which the networks can't see. It ignores anything beyond the visible rows, so it isn't an upper bound.
"""
import json
import sys
from pathlib import Path

import numpy as np

from lab import scoring

import game

DEATH_COST = 500.0
COLUMNS = np.arange(game.SIZE)
LANDING = np.stack(
    [COLUMNS, np.maximum(COLUMNS - 1, 0), np.minimum(COLUMNS + 1, game.SIZE - 1)], axis=1
)  # LANDING[column, action]
ACTION = np.arange(game.ACTIONS)[None, :]


def choose(g):
    value = np.zeros((game.SIZE, game.ACTIONS))  # value[column, last action]
    best = None
    for row in range(0, game.PLANE_ROW):  # Furthest row first, ending with the row about to land.
        outcome = g.green[row][LANDING] - DEATH_COST * g.red[row][LANDING]
        actual = outcome + np.where(g.red[row][LANDING], 0.0, value[LANDING, ACTION])
        # q[column, last, action]: the action is taken unless the last one repeats.
        q = (1 - game.STICKY) * actual[:, None, :] + game.STICKY * actual[:, :, None]
        value = q.max(axis=2)
        best = q
    return int(np.argmax(best[g.plane, g.last_action]))


def run_episode(seed):
    g = game.Game(seed)
    score, steps, done = 0, 0, False
    while not done and steps < game.STEP_CAP:
        reward, done = g.step(choose(g))
        score += reward
        steps += 1
    return score, steps, done


def _worker(args):
    return run_episode(args[1])


if __name__ == "__main__":
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    rows = scoring.score_episodes(_worker, "planner.py", episodes, scoring.DEFAULT_SEED)
    result = scoring.summarize(
        rows,
        label="planner_reference",
        note="Non-network lookahead over visible rows, with knowledge of the last action",
        weights="planner.py",
        seed=scoring.DEFAULT_SEED,
        sticky=game.STICKY,
        step_cap=game.STEP_CAP,
    )
    Path("results/planner_reference.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
