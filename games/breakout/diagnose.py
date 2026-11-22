"""Assisted-attempt tool: play episodes on seeds separate from the scored ones and classify each death.

Prints counts of what the paddle and ball were doing at death, plus the last few frames of some examples.
Every forward pass is counted, since assisted attempts must report what they used.
"""
import argparse
import json
import logging
from collections import Counter

import numpy as np

import policy

logging.disable(logging.WARNING)
from minatar import Environment  # noqa: E402

ACTIONS = "nlurdf"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=5_000_000)
    parser.add_argument("--examples", type=int, default=6)
    args = parser.parse_args()

    weights = policy.load(args.weights)
    forward_passes = 0
    causes = Counter()
    scores = []
    examples = []
    for i in range(args.episodes):
        seed = args.seed + i
        env = Environment("breakout", sticky_action_prob=0.1)
        env.seed(seed)
        env.reset()
        rng = np.random.default_rng([seed, 1])
        game = env.env
        history = []
        score, steps, done = 0, 0, False
        while not done and steps < 10_000:
            action = policy.sample_action(weights, policy.encode(env.state()), rng)
            forward_passes += 1
            before = (game.ball_y, game.ball_x, game.last_y, game.last_x, game.pos, game.ball_dir)
            previous = env.last_action
            reward, done = env.act(action)
            sticky = env.last_action != action
            history.append((*before, ACTIONS[action], ACTIONS[env.last_action], ACTIONS[previous], sticky))
            score += reward
            steps += 1
        scores.append(score)
        if not done:
            causes["reached cap"] += 1
            continue
        y, x, _, _, pos, direction, *_ = history[-1]
        side = 1 if direction == 2 else -1
        gap = (pos - x) * side  # After the final move: positive = paddle ahead of the ball's travel.
        recent_sticky = any(h[-1] for h in history[-6:])
        causes[f"gap={gap:+d} sticky_in_last_6={recent_sticky}"] += 1
        if len(examples) < args.examples:
            examples.append((seed, score, history[-12:]))

    print("episodes", args.episodes, "forward_passes", forward_passes, "mean", float(np.mean(scores)))
    print(json.dumps(causes.most_common(), indent=0))
    print("frames: y x | last_y last_x | paddle | dir | wanted acted previous sticky")
    for seed, score, frames in examples:
        print(f"-- seed {seed} score {score}")
        for f in frames:
            print(*f)


if __name__ == "__main__":
    main()
