"""Assisted-attempt tool: play episodes on seeds separate from the scored ones and explain deaths and misses.

Every forward pass is counted, since assisted attempts must report what they used.
"""
import argparse
import json
from collections import Counter

import numpy as np

from lab import network

import evaluate
import game

ACTIONS = "slr"


def landing(column, action):
    if action == game.LEFT:
        return max(0, column - 1)
    if action == game.RIGHT:
        return min(game.SIZE - 1, column + 1)
    return column


def clean_options(g):
    """Per action: it doesn't land on a red, and repeating it next step wouldn't either."""
    result = []
    for action in (game.STAY, game.LEFT, game.RIGHT):
        target = landing(g.plane, action)
        repeat = landing(target, action)
        result.append(not g.red[8, target] and not g.red[7, repeat])
    return result


def board_text(g):
    rows = []
    for row in range(game.PLANE_ROW):
        rows.append("".join("R" if g.red[row, c] else "G" if g.green[row, c] else "." for c in range(game.SIZE)))
    rows.append("".join("P" if c == g.plane else "." for c in range(game.SIZE)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=5_000_000)
    parser.add_argument("--examples", type=int, default=4)
    args = parser.parse_args()

    weights = evaluate.load(args.weights)
    forward_passes = 0
    deaths = Counter()
    greens = Counter()
    scores, lengths, examples = [], [], []
    moved = Counter()
    chains = Counter()
    choice = Counter()
    for i in range(args.episodes):
        seed = args.seed + i
        g = game.Game(seed)
        rng = np.random.default_rng([seed, 1])
        score, steps, done = 0, 0, False
        history = []
        trail = []
        while not done and steps < game.STEP_CAP:
            wanted = network.sample_action(weights, g.state(), rng)
            forward_passes += 1
            before_plane, before_last = g.plane, g.last_action
            red_row, green_row = g.red[8].copy(), g.green[8].copy()
            history.append((board_text(g), ACTIONS[wanted]))
            clean = clean_options(g)
            choice["no clean option"] += not any(clean)
            choice["chose clean"] += clean[wanted]
            choice["chose unclean despite a clean one"] += any(clean) and not clean[wanted]
            reward, done = g.step(wanted)
            acted = g.last_action
            trail.append((wanted, acted, clean[wanted], any(clean)))
            moved[ACTIONS[acted]] += 1
            score += reward
            steps += 1
            if green_row.any():
                column = int(np.flatnonzero(green_row)[0])
                distance = abs(column - before_plane)
                greens["caught" if reward else f"missed distance {min(distance, 4)}{'+' if distance >= 4 else ''}"] += 1
            if done:
                wanted_cell = landing(before_plane, wanted)
                repeated = acted != wanted
                if repeated and not red_row[wanted_cell]:
                    kind = "repeat from a move" if before_last != game.STAY else "repeat of stay"
                    deaths[f"sticky: {kind}, wanted action was safe"] += 1
                else:
                    deaths["network chose the red cell" if not repeated else "repeat, wanted cell also red"] += 1
                chain = 0
                for w, a, _, _ in reversed(trail):
                    if w == a:
                        break
                    chain += 1
                previous = trail[-2] if len(trail) > 1 else None
                if chain >= 2:
                    chains[f"{min(chain, 3)}{'+' if chain >= 3 else ''} repeats in a row"] += 1
                elif previous is None or previous[2]:
                    chains["1 repeat, previous choice was clean"] += 1
                elif previous[3]:
                    chains["1 repeat, previous choice unclean though a clean one existed"] += 1
                else:
                    chains["1 repeat, no clean option on previous step"] += 1
                if len(examples) < args.examples:
                    examples.append((seed, score, history[-4:], ACTIONS[acted]))
        if not done:
            deaths["reached cap"] += 1
        scores.append(score)
        lengths.append(steps)

    print("episodes", args.episodes, "forward_passes", forward_passes,
          "mean", float(np.mean(scores)), "mean_steps", float(np.mean(lengths)))
    print("greens per step", sum(scores) / sum(lengths))
    print("deaths", json.dumps(deaths.most_common(), indent=0))
    print("how deaths happened", json.dumps(chains.most_common(), indent=0))
    print("choices per step", {k: round(v / sum(lengths), 5) for k, v in choice.items()})
    print("greens reaching row 8", json.dumps(greens.most_common(), indent=0))
    print("actions acted", dict(moved))
    for seed, score, frames, acted in examples:
        print(f"-- seed {seed} score {score}, last action acted: {acted}")
        for i in range(10):
            print("  ".join(f[0][i] for f in frames))
        print("wanted: " + "  ".join(f"{f[1]:<10}" for f in frames))


if __name__ == "__main__":
    main()
