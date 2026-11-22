"""Assisted-attempt tool: play games on seeds separate from the scored ones and explain how they end.

Also checks the network's flood fill against an exact search, on every position played. Forward passes are counted, since
assisted attempts must report what they used.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np  # noqa: E402

import flood_network as fn  # noqa: E402
import game  # noqa: E402
import opponents  # noqa: E402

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


def exact_counts(g, action):
    """What the maps should hold if the fill is complete: cells only I reach first or tie, and cells the opponent does."""
    target = game.moved(g.me, action)
    occupied = g.occupied()
    if not game.on_board(target) or occupied[target]:
        return None
    blocked = occupied.copy()
    blocked[target] = True
    mine = opponents.distances(blocked, target)
    theirs = opponents.distances(blocked, g.them)
    my_cells, their_cells = 1, 0  # The target itself is mine.
    for r in range(game.SIZE):
        for c in range(game.SIZE):
            if (r, c) == target or (r, c) == g.them or occupied[r, c]:
                continue
            a = mine[r][c] + 1 if mine[r][c] > 0 else None
            b = theirs[r][c] if theirs[r][c] > 0 else None
            if a is not None and (b is None or a <= b):
                my_cells += 1
            if b is not None and (a is None or b <= a):
                their_cells += 1
    return my_cells, their_cells


def separated_regions(g):
    """Free cells each head can reach, if no cell is reachable by both. Otherwise None."""
    occupied = g.occupied()
    mine = opponents.distances(occupied, g.me)
    theirs = opponents.distances(occupied, g.them)
    my_cells = {(r, c) for r in range(game.SIZE) for c in range(game.SIZE) if mine[r][c] > 0}
    their_cells = {(r, c) for r in range(game.SIZE) for c in range(game.SIZE) if theirs[r][c] > 0}
    if my_cells & their_cells:
        return None
    return len(my_cells), len(their_cells)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=5_000_000)
    parser.add_argument("--examples", type=int, default=2)
    args = parser.parse_args()
    weights = fn.load(args.weights)
    total_passes = checks = mismatches = 0
    mismatch_example = None
    for name, opponent in opponents.OPPONENTS.items():
        endings = Counter()
        lengths, results, examples = [], [], []
        splits = Counter()
        for i in range(args.episodes):
            seed = args.seed + i
            g = game.Game(seed, opponent)
            rng = np.random.default_rng([seed, 1])
            result, steps = None, 0
            first_split = None
            while result is None:
                first_split = first_split or separated_regions(g)
                state = g.state()
                maps = fn.run(weights, state)
                total_passes += 1
                for a in range(fn.ACTIONS):
                    exact = exact_counts(g, a)
                    found_mine = int(((maps["last_mine"][a] + 1) / 2).sum().round())
                    found_theirs = int(((maps["last_theirs"][a] + 1) / 2).sum().round())
                    if exact is None:
                        if found_mine != 0:
                            mismatches += 1
                    else:
                        checks += 1
                        if exact != (found_mine, found_theirs):
                            mismatches += 1
                            mismatch_example = mismatch_example or (seed, steps, a, exact, (found_mine, found_theirs), board_text(g))
                action = fn.sample_action(weights, state, rng)
                total_passes += 1
                their_action = opponent(g.occupied(), g.them, g.me, g.rng)
                mine, theirs = game.moved(g.me, action), game.moved(g.them, their_action)
                my_reason = crash_reason(g, g.me, action, theirs)
                their_reason = crash_reason(g, g.them, their_action, mine)
                board = board_text(g)
                last_logits = fn.logits(weights, state)
                total_passes += 1
                result = g.resolve(action, their_action)
                steps += 1
            lengths.append(steps)
            results.append(result)
            endings[f"network: {my_reason or 'ok'} / opponent: {their_reason or 'ok'}"] += 1
            if first_split is None:
                splits["never separated", result] += 1
            else:
                kind = "more room" if first_split[0] > first_split[1] else "less room" if first_split[0] < first_split[1] else "equal room"
                splits[kind, result] += 1
            if len(examples) < args.examples and result != 1.0:
                examples.append((seed, result, steps, ACTIONS[action], ACTIONS[their_action], board, last_logits))
        print(f"== {name}: score {np.mean(results):.3f}, mean steps {np.mean(lengths):.1f}")
        print(json.dumps(endings.most_common(8)))
        print("when the heads separate (room for the network vs opponent), and the result:")
        print({f"{kind}, {result}": n for (kind, result), n in sorted(splits.items())})
        for seed, result, steps, action, their_action, board, z in examples:
            relative = np.round((z - z.max()) / (weights["w_output"][3] * 2), 2).tolist()
            print(f"-- seed {seed} result {result} at step {steps}, moves {action} against {their_action}, scores below best {relative}")
            print("\n".join(board))
    print("flood checks", checks, "mismatches", mismatches)
    if mismatch_example:
        print("first mismatch", mismatch_example[:5])
        print("\n".join(mismatch_example[5]))
    print("forward_passes", total_passes, "episodes", args.episodes * len(opponents.OPPONENTS))


if __name__ == "__main__":
    main()
