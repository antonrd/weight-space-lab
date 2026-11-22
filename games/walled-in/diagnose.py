"""Assisted-attempt tool: play games on seeds separate from the scored ones and explain how they end.

Every forward pass is counted, since assisted attempts must report what they used.
"""
import argparse
import json
from collections import Counter

import numpy as np

from lab import network

import evaluate
import game
import opponents

ACTIONS = "UDLR"


def crash_reason(g, head, action, other_target):
    cell = game.moved(head, action)
    if not game.on_board(cell):
        return "edge"
    if cell == other_target:
        return "same cell"
    if cell == g.me or cell == g.them:
        return "a head"
    if g.my_walls[cell]:
        return "network's wall"
    if g.their_walls[cell]:
        return "opponent's wall"
    return None


def board_text(g):
    rows = []
    for r in range(game.SIZE):
        row = ""
        for c in range(game.SIZE):
            cell = (r, c)
            row += "A" if cell == g.me else "B" if cell == g.them else "a" if g.my_walls[cell] else "b" if g.their_walls[cell] else "."
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=5_000_000)
    parser.add_argument("--examples", type=int, default=2)
    args = parser.parse_args()
    weights = evaluate.load(args.weights)
    total_passes = 0
    for name, opponent in opponents.OPPONENTS.items():
        endings = Counter()
        lengths = []
        results = []
        examples = []
        for i in range(args.episodes):
            seed = args.seed + i
            g = game.Game(seed, opponent)
            rng = np.random.default_rng([seed, 1])
            result, steps = None, 0
            while result is None:
                action = network.sample_action(weights, g.state(), rng)
                total_passes += 1
                their_action = opponent(g.occupied(), g.them, g.me, g.rng)
                mine, theirs = game.moved(g.me, action), game.moved(g.them, their_action)
                my_reason = crash_reason(g, g.me, action, theirs)
                their_reason = crash_reason(g, g.them, their_action, mine)
                board = board_text(g)
                result = g.resolve(action, their_action)
                steps += 1
            lengths.append(steps)
            results.append(result)
            endings[f"network: {my_reason or 'ok'} / opponent: {their_reason or 'ok'}"] += 1
            if len(examples) < args.examples and result != 1.0:
                examples.append((seed, result, steps, ACTIONS[action], board))
        print(f"== {name}: score {np.mean(results):.3f}, mean steps {np.mean(lengths):.1f}")
        print(json.dumps(endings.most_common(8)))
        for seed, result, steps, action, board in examples:
            print(f"-- seed {seed} result {result} at step {steps}, last action {action}")
            print("\n".join(board))
    print("forward_passes", total_passes, "episodes", args.episodes * len(opponents.OPPONENTS))


if __name__ == "__main__":
    main()
