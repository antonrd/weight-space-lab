"""Assisted attempt 3: attempt 2 with safety priced for much longer games, and its tie-break corrected.

Diagnosis of attempt 2: deaths were again all repeated actions, now mostly repeats of staying. When a red was
coming down the plane's column, staying and moving could carry the same repeat penalty, and only moving paid the
"must move again" cost, so the tie went to staying. That's backwards, since staying also forces a move next step.

Changes: "must move again" now applies to every option. A death is priced at 1,000 greens rather than 160, as games
at the cap would score about that many, so one repeat costs 80,000 and two cost 8,000.

Earlier change, from attempt 2: risks are priced by their odds of causing a death.

Set every weight of a 300 -> 32 -> 32 -> 3 tanh network for Airplane. This script imports only NumPy and hashlib.

Input index = (row * 10 + column) * 3 + channel, channels: plane 0, red 1, green 2. Objects are visible on rows
0 to 8, and an object on row 8 lands on row 9 after the plane's move. Actions: 0 stay, 1 left, 2 right.

Idea: a single unit can't relate objects to the plane across all 10 columns, because that needs an AND between
the plane's cell and each object cell. So each plane column gets its own first-layer units, and a large weight on
the plane's cell switches off every unit except those of the current column.

For a plane column c, each option has a score that is a weighted sum over all object cells:
- A red about to land on the option's cell dominates everything. The path rule means a free option always exists.
- The cell a repeated action would reach next step is the next priority. The state doesn't show the last action,
  so this is scored as if the option chosen now is the one that would repeat.
- Reachable greens add value, more for nearer rows and smaller column distance.
- Reds further up the option's column add a smaller penalty, and a very small term favours the centre.

Scores are integers, so one unit can hold a difference and fire only if it's at least 1. Ties mean staying.

Layer 1: left > stay, right > stay and left > right, per column. Columns 0 and 9 need only one comparison.
Layer 2: left is chosen if left > stay and left > right, right if right > stay and not left > right.
Output: one logit per action, near-deterministic.
"""
import hashlib

import numpy as np

PLANE, RED, GREEN = 0, 1, 2
STAY, LEFT, RIGHT = 0, 1, 2
DIRECTION = {STAY: 0, LEFT: -1, RIGHT: 1}

K_COMPARE = 8.0
GATE = 1_000_000_000.0
K_AND = 5.0
C = 10.0

LAND_ON_RED = 10_000_000
REPEAT_INTO_RED = 80_000
REPEAT_TWICE_INTO_RED = 8_000
MUST_MOVE_AGAIN = 2_000
RED_ROW_7_NEARBY = 800
RED_ROW_6_SAME = 8_000
RED_ROW_6_NEXT_TO = 800
RED_ROW_5_SAME = 800
RED_ROW_4_SAME = 80
GREEN_BASE = {8: 800, 7: 400, 6: 200, 5: 100, 4: 50, 3: 25, 2: 12, 1: 6, 0: 3}
CENTRE = 3


def idx(row, column, channel):
    return (row * 10 + column) * 3 + channel


def clamp(column):
    return max(0, min(9, column))


def option_score(c, action):
    """Coefficients of one option's score on red and green cells, plus a constant."""
    d = DIRECTION[action]
    target = clamp(c + d)
    repeat = clamp(target + d) if d else c
    red = np.zeros((9, 10))
    green = np.zeros((9, 10))

    red[8, target] -= LAND_ON_RED
    red[7, repeat] -= REPEAT_INTO_RED
    red[7, target] -= MUST_MOVE_AGAIN
    if d:
        red[6, clamp(repeat + d)] -= REPEAT_TWICE_INTO_RED
    for offset in (-2, -1, 1, 2):
        if 0 <= target + offset <= 9:
            red[7, target + offset] -= RED_ROW_7_NEARBY
    red[6, target] -= RED_ROW_6_SAME
    for neighbour in (target - 1, target + 1):
        if 0 <= neighbour <= 9:
            red[6, neighbour] -= RED_ROW_6_NEXT_TO
    red[5, target] -= RED_ROW_5_SAME
    red[4, target] -= RED_ROW_4_SAME

    for row, base in GREEN_BASE.items():
        steps_left = 8 - row
        for column in range(10):
            distance = abs(column - target)
            if distance <= steps_left:
                green[row, column] += base + (steps_left - distance) * base // 8

    constant = -CENTRE * abs(2 * target - 9)
    return red, green, constant


W1 = np.zeros((32, 300))
b1 = np.zeros(32)
W2 = np.zeros((32, 32))
b2 = np.zeros(32)
W3 = np.zeros((3, 32))
b3 = np.zeros(3)

next_layer1 = 0


def comparison(c, better, worse):
    """A first-layer unit that fires only with the plane on column c and score(better) >= score(worse) + 1."""
    global next_layer1
    unit = next_layer1
    next_layer1 += 1
    red_a, green_a, constant_a = option_score(c, better)
    red_b, green_b, constant_b = option_score(c, worse)
    for row in range(9):
        for column in range(10):
            W1[unit, idx(row, column, RED)] = K_COMPARE * (red_a[row, column] - red_b[row, column])
            W1[unit, idx(row, column, GREEN)] = K_COMPARE * (green_a[row, column] - green_b[row, column])
    W1[unit, idx(9, c, PLANE)] = K_COMPARE * GATE
    b1[unit] = K_COMPARE * (-GATE + constant_a - constant_b - 0.5)
    return unit


next_layer2 = 0


def conjunction(literals):
    """A second-layer unit: AND of (first-layer unit, +1 or -1)."""
    global next_layer2
    unit = next_layer2
    next_layer2 += 1
    for source, sign in literals:
        W2[unit, source] = K_AND * sign
    b2[unit] = -K_AND * (len(literals) - 1)
    return unit


go_left = []
go_right = []
for c in range(10):
    if c == 0:
        go_right.append(conjunction([(comparison(c, RIGHT, STAY), 1)]))
    elif c == 9:
        go_left.append(conjunction([(comparison(c, LEFT, STAY), 1)]))
    else:
        left_over_stay = comparison(c, LEFT, STAY)
        right_over_stay = comparison(c, RIGHT, STAY)
        left_over_right = comparison(c, LEFT, RIGHT)
        go_left.append(conjunction([(left_over_stay, 1), (left_over_right, 1)]))
        go_right.append(conjunction([(right_over_stay, 1), (left_over_right, -1)]))

# Output: a move's logit is +C when one of its units fires and -C otherwise. Stay is the opposite.
for unit in go_left:
    W3[LEFT, unit] = C
b3[LEFT] = C * (len(go_left) - 1)
for unit in go_right:
    W3[RIGHT, unit] = C
b3[RIGHT] = C * (len(go_right) - 1)
for unit in go_left + go_right:
    W3[STAY, unit] = -C
b3[STAY] = C - C * (len(go_left) + len(go_right))

assert next_layer1 == 26 and next_layer2 == 18
assert W1.size + b1.size + W2.size + b2.size + W3.size + b3.size == 10_787

path = "weights/attempt_3.npz"
np.savez(path, W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)
digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
print(digest, path)
print("nonzero weights:", sum(int(np.count_nonzero(a)) for a in (W1, b1, W2, b2, W3, b3)))
