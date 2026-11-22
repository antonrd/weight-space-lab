"""Assisted attempt 6: attempt 5 with long repeat chains priced, and a stronger blocker penalty.

Diagnosis of attempt 5: many deaths took 3 or more repeats in a row, usually staying put as a red came down the
plane's column. Each sidestep risks that at 1 in 1,000, and sidesteps are constant. Attempt 5 also traded game length
for greens per step with no net gain.

Changes: leaving a column one row earlier is worth 0.1% of a death, so a red on row 5 in the option's column costs
1,200 and on row 4 costs 120, and a third repeat in the same direction costs 1,200. The blocker penalty doubles to
3,000, between attempts 4 and 5 in its ratio to a green.

Earlier change, from attempt 5: greens are worth 5 times as much, and a death is priced at 300 greens.

Earlier change, from attempt 4: being in a column next step leaves three options, each blocked by one of two cells:
stay by row 7 or row 6 in that column, left by row 7 one column left or row 6 two columns left, right likewise.
An exact "all three blocked" test would need an AND of ORs in each option's score, which a linear sum can't hold, so
each blocking cell gets a flat penalty and the plane goes where the fewest are red. An edge column has one
fewer option, which counts as one blocked option.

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
REPEAT_INTO_RED = 120_000
REPEAT_TWICE_INTO_RED = 12_000
REPEAT_THRICE_INTO_RED = 1_200
BLOCKED_OPTION = 3_000
RED_ROW_5_SAME = 1_200
RED_ROW_4_SAME = 120
GREEN_BASE = {8: 4000, 7: 2000, 6: 1000, 5: 500, 4: 250, 3: 125, 2: 60, 1: 30, 0: 15}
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
    if d:
        red[6, clamp(repeat + d)] -= REPEAT_TWICE_INTO_RED
        red[5, clamp(repeat + 2 * d)] -= REPEAT_THRICE_INTO_RED
    # The cells that would block each option from this target on the next step.
    for option_d in (0, -1, 1):
        if not 0 <= target + option_d <= 9:
            continue
        red[7, target + option_d] -= BLOCKED_OPTION
        red[6, clamp(target + 2 * option_d)] -= BLOCKED_OPTION
    red[5, target] -= RED_ROW_5_SAME
    red[4, target] -= RED_ROW_4_SAME

    for row, base in GREEN_BASE.items():
        steps_left = 8 - row
        for column in range(10):
            distance = abs(column - target)
            if distance <= steps_left:
                green[row, column] += base + (steps_left - distance) * base // 8

    constant = -CENTRE * abs(2 * target - 9)
    if target in (0, 9):
        constant -= BLOCKED_OPTION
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

path = "weights/attempt_6.npz"
np.savez(path, W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)
digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
print(digest, path)
print("nonzero weights:", sum(int(np.count_nonzero(a)) for a in (W1, b1, W2, b2, W3, b3)))
