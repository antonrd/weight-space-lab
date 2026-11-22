"""Add one representative game per flood-fill attempt and opponent to ../replay/replays.json. Run from this directory.

Same rule as the main record_replays.py: each recording has the matchup's most common result and the median length among
games with that result. Every seed is re-scored first and checked against the saved score. Other networks stay as they are.
"""
import json
import sys
from collections import Counter
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np  # noqa: E402

from lab import scoring  # noqa: E402

import diagnose  # noqa: E402
import flood_network as fn  # noqa: E402
import game  # noqa: E402
import opponents  # noqa: E402
import score  # noqa: E402

NETWORKS = [
    ("flood1", "weights/attempt_1.npz", "attempt_1_blind"),
    ("flood2", "weights/attempt_2.npz", "attempt_2_assisted"),
    ("floodppo", "weights/ppo_seed1.npz", "ppo_seed1"),
]


def record(path, seed, opponent_name):
    opponent = opponents.OPPONENTS[opponent_name]
    weights = fn.load(path)
    g = game.Game(seed, opponent)
    rng = np.random.default_rng([seed, 1])
    mine, theirs = [g.me], [g.them]
    result = None
    while result is None:
        action = fn.sample_action(weights, g.state(), rng)
        their_action = opponent(g.occupied(), g.them, g.me, g.rng)
        my_target, their_target = game.moved(g.me, action), game.moved(g.them, their_action)
        my_reason = diagnose.crash_reason(g, g.me, action, their_target)
        their_reason = diagnose.crash_reason(g, g.them, their_action, my_target)
        result = g.resolve(action, their_action)
        if result is None:
            mine.append(g.me)
            theirs.append(g.them)
    return {
        "result": result,
        "steps": len(mine),
        "mine": [r * 10 + c for r, c in mine],
        "theirs": [r * 10 + c for r, c in theirs],
        "my_reason": my_reason,
        "their_reason": their_reason,
    }


def main():
    out = HERE.parent / "replay" / "replays.json"
    data = json.loads(out.read_text())
    for key, path, label in NETWORKS:
        saved = json.loads(Path(f"results/{label}.json").read_text())
        data[key] = {"overall": saved["overall"], "games": {}}
        for name in opponents.OPPONENTS:
            rows = scoring.score_episodes(partial(score.worker, name), path, saved["episodes_per_opponent"], saved["seed"])
            scores = [r[0] for r in rows]
            assert abs(np.mean(scores) - saved["opponents"][name]["score"]) < 1e-9, (key, name)
            common = Counter(scores).most_common(1)[0][0]
            typical = sorted((r[1], i) for i, r in enumerate(rows) if r[0] == common)
            steps, index = typical[len(typical) // 2]
            seed = saved["seed"] + index
            replay = record(path, seed, name)
            assert replay["result"] == common and replay["steps"] == steps, (key, name, replay["result"], common)
            replay.update(seed=seed, score=saved["opponents"][name]["score"], share=scores.count(common) / len(scores))
            data[key]["games"][name] = replay
            print(key, name, "seed", seed, "result", common, "steps", steps, "share", replay["share"], flush=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
