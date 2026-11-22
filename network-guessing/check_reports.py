"""Check claims in the three reports against the game code and the weights. Prints results and writes no files.

Unlike the reports, this does run a network: case 3 plays games to see where it goes and how it crashes.
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

GAMES = Path(__file__).resolve().parent.parent / "games"
sys.path.insert(0, str(GAMES / "walled-in"))

from lab import network

import game as walled_in
import opponents

GAMES_PER_OPPONENT = 300
FIRST_SEED = 7_000_000  # Separate from the scored seeds (20261105 onward) and the diagnostic ones (5000000 onward).


def fold(u):
    """A ball's unfolded column mapped onto the board. MinAtar's wall clamp repeats columns 0 and 9, a period of 20."""
    return -1 - u if u < 0 else 19 - u if u > 9 else u


def triangle_18(u):
    """A plain reflection without the repeated column, a period of 18."""
    u %= 18
    return u if u <= 9 else 18 - u


def landing_column(row, column, direction):
    """Where a ball going down reaches row 8, using the wall rule in minatar/environments/breakout.py."""
    while row < 8:
        column += direction
        if not 0 <= column <= 9:
            column = max(0, min(9, column))
            direction = -direction
        row += 1
    return column


def check_case_1():
    print("Case 1: Breakout")
    weights = np.load(GAMES / "breakout" / "weights" / "attempt_4.npz")
    W1 = weights["W1"]
    ball = lambda row, column: (row * 10 + column) * 4 + 1
    # Units 0 and 1 hold the two edges of the catch window for a ball going down and right, units 4 and 5 for left.
    for name, direction, low_unit, high_unit, edge in (("right", 1, 0, 1, min), ("left", -1, 4, 5, max)):
        inside = edge_is_18 = fold_inside = total = 0
        for row in range(8):
            for column in range(10):
                window = W1[low_unit, ball(row, column)] / 10, W1[high_unit, ball(row, column)] / 10
                u = column + direction * (8 - row)
                total += 1
                inside += landing_column(row, column, direction) in window
                fold_inside += fold(u) in window
                edge_is_18 += edge(window) == triangle_18(u)
        print(f"  going down and {name}: landing column inside the two-column window {inside}/{total}, "
              f"fold inside it {fold_inside}/{total}, {edge.__name__} edge fits an 18-step pattern {edge_is_18}/{total}")
    print("  weights on the brick channel:", np.count_nonzero(W1[:, 3::4]))
    print("  outputs with incoming weights:", np.flatnonzero(np.abs(weights["W3"]).sum(1)).tolist())


def check_case_2():
    print("Case 2: Airplane")
    W1 = np.load(GAMES / "airplane" / "weights" / "attempt_6.npz")["W1"]
    red = lambda row, column: (row * 10 + column) * 3 + 1
    # write_weights_6.py: K_COMPARE 8, REPEAT_INTO_RED 120,000, BLOCKED_OPTION 3,000.
    predicted = {-1: 8 * 3_000, 0: 8 * 120_000, 1: 0, 2: -8 * (120_000 + 3_000)}
    print("  predicted row 7 weights in right-vs-stay, by the red's column relative to the plane:", predicted)
    for plane_column, unit in ((3, 8), (4, 11), (5, 14)):
        found = {k: int(W1[unit, red(7, plane_column + k)]) for k in predicted}
        print(f"  plane column {plane_column}: {found}, matches {found == predicted}")


def play_case_3(weights):
    visits = np.zeros((10, 10, 4))
    crashes = Counter()
    for opponent in opponents.OPPONENTS.values():
        for i in range(GAMES_PER_OPPONENT):
            seed = FIRST_SEED + i
            game = walled_in.Game(seed, opponent)
            rng = np.random.default_rng([seed, 1])
            result = None
            while result is None:
                state = game.state()
                visits += state.reshape(10, 10, 4)
                action = network.sample_action(weights, state, rng)
                target = walled_in.moved(game.me, action)
                off_board = not walled_in.on_board(target)
                into_wall = not off_board and game.occupied()[target]
                result = game.step(action)
            crashes["off the board" if off_board else "into a wall" if into_wall else "no crash of its own"] += 1
    return visits, crashes


def check_case_3():
    print("Case 3: Walled In")
    with np.load(GAMES / "walled-in" / "weights" / "ppo_seed1.npz") as data:
        weights = {name: data[name] for name in data.files}
    for name in ("W1", "W2", "W3"):
        values = np.linalg.svd(weights[name], compute_uv=False)
        print(f"  {name} singular values: top two {values[:2].round(2).tolist()}, median {np.median(values):.2f}")
    print(f"  orthogonal initialisation gain in train_ppo.py: sqrt(2) = {np.sqrt(2):.2f}, on the hidden layers")
    rows = weights["W3"] - weights["W3"].mean(0)
    correlation = np.corrcoef(rows)
    print(f"  action rows: up vs down {correlation[0, 1]:.2f}, left vs right {correlation[2, 3]:.2f}")

    visits, crashes = play_case_3(weights)
    head = visits[:, :, 0]
    edge = np.ones((10, 10), dtype=bool)
    edge[1:9, 1:9] = False
    games = GAMES_PER_OPPONENT * len(opponents.OPPONENTS)
    print(f"  {games} games, {int(head.sum())} head steps: {dict(crashes)}")
    print(f"  head steps on edge cells: {head[edge].sum() / head.sum():.1%}, and edge cells are {edge.mean():.0%} of the board")
    print(f"  head steps in column 0: {int(head[:, 0].sum())}")


if __name__ == "__main__":
    check_case_1()
    check_case_2()
    check_case_3()
