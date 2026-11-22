"""Assisted attempt 2: the blind design plus a fix for the state right after a paddle bounce.

Diagnosis of attempt 1: most deaths left the paddle two columns behind a ball moving away at the same
speed. Holding still after each bounce wasted a move, and long shots need nearly every move.

Fix: after a bounce the paddle is under the ball's old column (straight) or new column (reversed), so
(ball - paddle) + (trail - paddle) gives the true direction. At the walls that sum is 0, so a small
per-column term settles it.

Sets every weight of a 400 -> 32 -> 32 -> 6 tanh network for MinAtar Breakout.

Deliberately imports only NumPy and hashlib, never MinAtar or the harness. Nothing here runs the network.

Input index = (y * 10 + x) * 4 + channel, channels: paddle 0, ball 1, trail 2, brick 3.
Each of paddle, ball and trail is one-hot, so a linear unit reading one of them is an arbitrary lookup
table over cells, and a sum of two is an additive table.

Rules the design relies on (minatar/environments/breakout.py):
- The paddle moves first, then the ball moves one cell along a diagonal.
- Hitting a side wall clamps x for one step, so columns repeat: ... 8 9 9 8 ... and ... 1 0 0 1 ...
- With the ball on row 8 moving down, the ball survives if the paddle ends on the ball's current column
  (straight bounce, horizontal direction kept) or the column it is moving to (horizontal direction reversed).
- After any bounce off a brick, the paddle or the ceiling, y stays the same for that step.

Strategy:
1. Going down: head for the column where the ball will be on row 8, then wait there. A waiting paddle's
   last action is no-op, so a sticky repeat cannot knock it out of position.
2. Going up: head for where the ball would land if it turned at the next possible row. This leaves the
   paddle early and ahead, and the error is correctable if the ball travels higher.
3. At contact with the paddle on the ball's column, tie "stay" and "move with the ball". Both are safe and
   give the two different bounces. The randomness stops the ball settling into a loop that misses the
   remaining bricks.

Layer 1 computes comparisons and direction flags. Layer 2 ANDs them. The output layer sums them into logits.
"""
import hashlib

import numpy as np

PADDLE, BALL, TRAIL = 0, 1, 2
NOOP, LEFT, RIGHT = 0, 1, 3

K_COMPARE = 10.0
K_DIRECTION = 5.0
K_VERTICAL = 16.0
K_ROW = 8.0
K_AND = 5.0
C = 10.0

# Additive table for true horizontal direction: b[ball x] + t[trail x] is +1 or -1, including the
# clamped wall steps and the initial state, where ball and trail share a column.
BALL_DIR = [-9, -9, -7, -7, -5, -5, -3, -3, -1, -1]
TRAIL_DIR = [10, 8, 8, 6, 6, 4, 4, 2, 2, 0]

CLASSES = [(+1, "down"), (+1, "up"), (-1, "down"), (-1, "up")]


def idx(y, x, channel):
    return (y * 10 + x) * 4 + channel


def fold(u):
    """Map an unfolded column onto the board, with the clamp repeating 0 and 9."""
    if u < 0:
        return -1 - u
    if u > 9:
        return 19 - u
    return u


def target(y, x, d, vertical):
    if vertical == "down":
        return fold(x + d * (8 - y))
    if y >= 4:
        # Assume the ball turns on row 4, against the lowest brick row.
        return fold(x + d * (y + 1))
    # Above row 4, assume it turns at the next step.
    return fold(x + d * (9 - y))


W1 = np.zeros((32, 400))
b1 = np.zeros(32)
W2 = np.zeros((32, 32))
b2 = np.zeros(32)
W3 = np.zeros((6, 32))
b3 = np.zeros(6)

# Layer 1: for each direction class, G = target - paddle column. HI means G >= 1, LO means G >= 0.
HI = {}
LO = {}
for i, cls in enumerate(CLASSES):
    HI[cls], LO[cls] = 2 * i, 2 * i + 1
    for unit, bias in ((HI[cls], -0.5), (LO[cls], 0.5)):
        for y in range(9):
            for x in range(10):
                W1[unit, idx(y, x, BALL)] = K_COMPARE * target(y, x, cls[0], cls[1])
        for x in range(10):
            W1[unit, idx(9, x, PADDLE)] = -K_COMPARE * x
        b1[unit] = K_COMPARE * bias

# Layer 1: ball moving right.
MOVING_RIGHT = 8
for y in range(10):
    for x in range(10):
        W1[MOVING_RIGHT, idx(y, x, BALL)] = K_DIRECTION * BALL_DIR[x]
        W1[MOVING_RIGHT, idx(y, x, TRAIL)] = K_DIRECTION * TRAIL_DIR[x]

# Layer 1: ball moving down. s = dy + 0.25 - 0.5 * [ball on row 8].
# dy = 0 means a bounce: downwards everywhere except row 8, where it just left the paddle.
MOVING_DOWN = 9
for y in range(10):
    for x in range(10):
        W1[MOVING_DOWN, idx(y, x, BALL)] = K_VERTICAL * (y - (0.5 if y == 8 else 0.0))
        W1[MOVING_DOWN, idx(y, x, TRAIL)] = -K_VERTICAL * y
b1[MOVING_DOWN] = K_VERTICAL * 0.25

# Layer 1: ball on row 8.
ROW_8 = 10
for x in range(10):
    W1[ROW_8, idx(8, x, BALL)] = K_ROW
b1[ROW_8] = -0.5 * K_ROW

# Layer 1: true direction straight after a paddle bounce, only meaningful on row 8 going up.
AFTER_BOUNCE_RIGHT = 11
WALL_TERM = {0: 0.5, 9: -0.5}
for y in range(10):
    for x in range(10):
        W1[AFTER_BOUNCE_RIGHT, idx(y, x, BALL)] = K_ROW * (x + WALL_TERM.get(x, 0.0))
        W1[AFTER_BOUNCE_RIGHT, idx(y, x, TRAIL)] = K_ROW * x
for x in range(10):
    W1[AFTER_BOUNCE_RIGHT, idx(9, x, PADDLE)] = -2 * K_ROW * x

# Layer 2: AND of literals, each (layer 1 unit, +1 or -1).
next_unit = 0


def conjunction(literals):
    global next_unit
    unit = next_unit
    next_unit += 1
    for source, sign in literals:
        W2[unit, source] = K_AND * sign
    b2[unit] = -K_AND * (len(literals) - 1)
    return unit


def direction_literals(cls):
    d, vertical = cls
    return [(MOVING_RIGHT, d), (MOVING_DOWN, 1 if vertical == "down" else -1)]


go_right = []
go_left = []
for cls in CLASSES:
    gate = direction_literals(cls)
    if cls[1] == "up":
        # On row 8 going up the trail may show the old direction, so use the after-bounce unit there.
        gate = gate + [(ROW_8, -1)]
        bounce_gate = [(AFTER_BOUNCE_RIGHT, cls[0]), (MOVING_DOWN, -1), (ROW_8, 1)]
        go_right.append(conjunction(bounce_gate + [(HI[cls], 1)]))
        go_left.append(conjunction(bounce_gate + [(LO[cls], -1)]))
    go_right.append(conjunction(gate + [(HI[cls], 1)]))
    go_left.append(conjunction(gate + [(LO[cls], -1)]))

# Contact on row 8 with the paddle exactly on the ball's column: also allow moving with the ball.
tie_right = conjunction(
    direction_literals((+1, "down"))
    + [(ROW_8, 1), (LO[(+1, "down")], 1), (HI[(+1, "down")], -1)]
)
tie_left = conjunction(
    direction_literals((-1, "down"))
    + [(ROW_8, 1), (LO[(-1, "down")], 1), (HI[(-1, "down")], -1)]
)

# Output logits. Inactive units are -1, active units +1.
# Right or left: +C when requested or tied, otherwise -C. No-op: +C unless a move is requested, then -C.
for unit in go_right + [tie_right]:
    W3[RIGHT, unit] = C
b3[RIGHT] = len(go_right) * C
for unit in go_left + [tie_left]:
    W3[LEFT, unit] = C
b3[LEFT] = len(go_left) * C
for unit in go_right + go_left:
    W3[NOOP, unit] = -C
b3[NOOP] = -(len(go_right) + len(go_left) - 1) * C
# The other three actions do nothing in Breakout and stay well below the rest.
for action in (2, 4, 5):
    b3[action] = -3 * C

assert W1.size + b1.size + W2.size + b2.size + W3.size + b3.size == 14_086

path = "weights/attempt_2.npz"
np.savez(path, W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)
digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
print(digest, path)
print("nonzero weights:", sum(int(np.count_nonzero(a)) for a in (W1, b1, W2, b2, W3, b3)))
