"""Record each network's median-scoring game from the 1,000 scored seeds, for the replay page.

Re-scores every seed first, checks the statistics against the saved result, then replays the chosen seed.
Objects are stored by the step they spawned on, since an object on row r at frame f spawned at frame f - r.
"""
import json
import sys
from pathlib import Path

import numpy as np

from lab import network, scoring

import evaluate
import game

NETWORKS = [
    ("empty", "weights/zero.npz", "empty_network"),
    ("attempt1", "weights/attempt_1.npz", "attempt_1_blind"),
    ("attempt2", "weights/attempt_2.npz", "attempt_2_assisted"),
    ("attempt3", "weights/attempt_3.npz", "attempt_3_assisted"),
    ("attempt4", "weights/attempt_4.npz", "attempt_4_assisted"),
    ("attempt5", "weights/attempt_5.npz", "attempt_5_assisted"),
    ("attempt6", "weights/attempt_6.npz", "attempt_6_assisted"),
    ("ppo1", "weights/ppo_seed1.npz", "ppo_seed1"),
    ("ppo2", "weights/ppo_seed2.npz", "ppo_seed2"),
    ("ppo3", "weights/ppo_seed3.npz", "ppo_seed3"),
]


def record(weights, seed):
    g = game.Game(seed)
    rng = np.random.default_rng([seed, 1])
    plane = [g.plane]
    red_spawn = [0]
    green_spawn = [-1]
    catches = []
    actions = ["s"]
    score, done = 0, False
    while not done and len(plane) - 1 < game.STEP_CAP:
        action = network.sample_action(weights, g.state(), rng)
        reward, done = g.step(action)
        score += reward
        frame = len(plane)
        if reward:
            catches.append(frame)
        plane.append(g.plane)
        red_spawn.append(int(sum(1 << c for c in np.flatnonzero(g.red[0]))))
        columns = np.flatnonzero(g.green[0])
        green_spawn.append(int(columns[0]) if len(columns) else -1)
        actions.append("slr"[g.last_action])
        check_board(g, red_spawn, green_spawn, frame)
    return {
        "score": int(score),
        "steps": len(plane) - 1,
        "lost": bool(done),
        "plane": plane,
        "red": red_spawn,
        "green": green_spawn,
        "catches": catches,
        "actions": "".join(actions),
    }


def check_board(g, red_spawn, green_spawn, frame):
    """The stored spawns must rebuild the game's own board."""
    for row in range(game.PLANE_ROW):
        spawned = frame - row
        red = red_spawn[spawned] if spawned >= 1 else 0
        green = green_spawn[spawned] if spawned >= 1 else -1
        for column in range(game.SIZE):
            assert g.red[row, column] == bool(red >> column & 1)
            assert g.green[row, column] == (green == column)


def main():
    out = Path(sys.argv[1])
    data = {}
    for key, path, label in NETWORKS:
        saved = json.loads(Path(f"results/{label}.json").read_text())
        rows = scoring.score_episodes(evaluate._worker, path, saved["episodes"], saved["seed"])
        scores = np.array([r[0] for r in rows])
        assert abs(scores.mean() - saved["mean"]) < 1e-9, (key, scores.mean(), saved["mean"])
        median = float(np.median(scores))
        index = int(np.argmin(np.abs(scores - median)))
        seed = saved["seed"] + index
        replay = record(evaluate.load(path), seed)
        assert replay["score"] == int(scores[index]), (key, replay["score"], scores[index])
        replay.update(key=key, run=label, seed=seed, mean=saved["mean"], median=median, at_cap=saved["episodes_at_cap"])
        data[key] = replay
        print(key, "seed", seed, "score", replay["score"], "steps", replay["steps"], "lost", replay["lost"], flush=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
