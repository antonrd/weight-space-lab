"""Record each network's median-scoring game from the 1,000 scored seeds, for the replay page.

Re-scores every seed first, checks the mean against the saved result, then replays the chosen seed.
"""
import json
import logging
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

import policy
import evaluate

logging.disable(logging.WARNING)
from minatar import Environment  # noqa: E402

NETWORKS = [
    ("empty", "weights/zero.npz", "random_policy"),
    ("ppo", None, None),  # Filled in below with the longest PPO run available.
    ("attempt1", "weights/attempt_1.npz", "attempt_1_blind"),
    ("attempt2", "weights/attempt_2.npz", "attempt_2_assisted"),
    ("attempt3", "weights/attempt_3.npz", "attempt_3_assisted"),
    ("attempt4", "weights/attempt_4.npz", "attempt_4_assisted"),
]


def record(weights, seed):
    env = Environment("breakout", sticky_action_prob=evaluate.STICKY)
    env.seed(seed)
    env.reset()
    rng = np.random.default_rng([seed, 1])
    game = env.env
    ball = [game.ball_y * 10 + game.ball_x]
    trail = [game.last_y * 10 + game.last_x]
    paddle = [game.pos]
    actions = ["n"]
    events = []
    score, done = 0, False
    while not done and len(ball) - 1 < evaluate.STEP_CAP:
        action = policy.sample_action(weights, policy.encode(env.state()), rng)
        bricks_before = game.brick_map.copy()
        reward, done = env.act(action)
        score += reward
        frame = len(ball)
        if np.count_nonzero(game.brick_map) > np.count_nonzero(bricks_before):
            events.append([frame, -1])
        for y, x in zip(*np.nonzero(bricks_before - game.brick_map > 0)):
            events.append([frame, int(y) * 10 + int(x)])
        ball.append(game.ball_y * 10 + game.ball_x)
        trail.append(game.last_y * 10 + game.last_x)
        paddle.append(game.pos)
        actions.append("nlurdf"[env.last_action])
    return {
        "score": int(score),
        "steps": len(ball) - 1,
        "lost": bool(done),
        "ball": ball,
        "trail": trail,
        "paddle": paddle,
        "actions": "".join(actions),
        "events": events,
    }


def main():
    out = Path(sys.argv[1])
    networks = []
    for key, path, label in NETWORKS:
        if key == "ppo":
            label = "ppo_100m" if Path("results/ppo_100m.json").exists() else "ppo_seed1"
            path = f"weights/{label}.npz"
        networks.append((key, path, label))

    data = {}
    for key, path, label in networks:
        saved = json.loads(Path(f"results/{label}.json").read_text())
        seeds = [saved["seed"] + i for i in range(saved["episodes"])]
        with mp.Pool() as pool:
            rows = pool.map(evaluate._worker, [(path, s) for s in seeds], chunksize=8)
        scores = np.array([r[0] for r in rows])
        assert abs(scores.mean() - saved["mean"]) < 1e-9, (key, scores.mean(), saved["mean"])
        median = float(np.median(scores))
        index = int(np.argmin(np.abs(scores - median)))
        replay = record(policy.load(path), seeds[index])
        assert replay["score"] == int(scores[index]), (key, replay["score"], scores[index])
        replay.update(
            key=key,
            run=label,
            seed=seeds[index],
            mean=saved["mean"],
            median=median,
            at_cap=saved["episodes_at_cap"],
        )
        data[key] = replay
        counts = {a: replay["actions"].count(a) for a in "nlurdf"}
        print(key, label, "seed", seeds[index], "score", replay["score"], "steps", replay["steps"],
              "lost", replay["lost"], counts, "paddle range", min(replay["paddle"]), max(replay["paddle"]))
    out.write_text(json.dumps(data, separators=(",", ":")))
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
