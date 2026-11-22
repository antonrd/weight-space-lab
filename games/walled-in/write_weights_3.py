"""Assisted attempt 3: sensors everywhere again, each quiet if a sidestep cell in its segment has a wall.

Diagnosis of attempts 1 and 2: with sensors on column 0 (attempt 1) the network sidesteps into its own wall, and
without them (attempt 2) it runs into opponent walls with a free cell beside it.

Change: sensors cover the whole route, and each has negative weights on the sidestep cells of its segment, in both
wall channels. It stays quiet if any of them has a wall, even if that isn't the head's own sidestep cell.

Set every weight of a 400 -> 32 -> 32 -> 4 tanh network for Walled In. This script imports only NumPy and hashlib.

Input index = (row * 10 + column) * 4 + channel, channels: my head 0, opponent's head 1, my walls 2, their walls 3.
Actions: 0 up, 1 down, 2 left, 3 right.

The limit: "is the cell ahead free?" needs an AND of the head's cell and a wall cell for each of 100 head cells, and
32 units can't give each one its own gate. So the design avoids needing that check for its own walls.

Route: each half of the board has a closed route through all 50 of its cells: up column 0, then back and forth along
rows 0 to 9 between columns 1 and 4. Which way to go is a lookup on the head's cell, so following it can't hit the
network's own wall for 50 moves. Each lookup is one unit per direction, reading only the head channel.

Sensing: each half's route is cut into 12 segments. A segment's unit fires if the head is in that segment and any
opponent wall is on a next-cell of that segment, so it can fire a few cells early but only from nearby. The network's
own walls are ignored, as they would always be there behind it.

Reaction: while a sensor fires, a second lookup replaces the route with a sidestep onto a neighbouring part of it.

Layer 1: 4 route units, 4 sidestep units, 24 sensors.
Layer 2: per direction, "route says this and no sensor fires", and "sidestep says this and a sensor fires".
Output: one logit per direction, near-deterministic.
"""
import hashlib

import numpy as np

ME, OPPONENT, MY_WALLS, THEIR_WALLS = 0, 1, 2, 3
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
DIRECTIONS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
SWAP = {UP: UP, DOWN: DOWN, LEFT: RIGHT, RIGHT: LEFT}

K_LOOKUP = 5.0
K_SENSOR = 8.0
GATE = 100.0
K_LOGIC = 5.0
C = 10.0
SEGMENTS_PER_HALF = 12


def idx(row, column, channel):
    return (row * 10 + column) * 4 + channel


def route_left_half(r, c):
    if c == 0:
        return UP if r > 0 else RIGHT
    if r % 2 == 0:
        return RIGHT if c < 4 else DOWN
    if c > 1:
        return LEFT
    return LEFT if r == 9 else DOWN


def sidestep_left_half(r, c):
    if c == 0:
        return RIGHT if r > 0 else DOWN
    if r % 2 == 0:
        return DOWN if c < 4 else RIGHT  # At the end of a row, the only unused side is across the middle.
    if c > 1 or r == 9:
        return DOWN if r < 9 else UP
    return LEFT


def route(r, c):
    return route_left_half(r, c) if c <= 4 else SWAP[route_left_half(r, 9 - c)]


def sidestep(r, c):
    return sidestep_left_half(r, c) if c <= 4 else SWAP[sidestep_left_half(r, 9 - c)]


def next_cell(r, c):
    dr, dc = DIRECTIONS[route(r, c)]
    return r + dr, c + dc


def cycle_from(start):
    cells = [start]
    while True:
        following = next_cell(*cells[-1])
        if following == start:
            break
        cells.append(following)
    assert len(cells) == 50 and len(set(cells)) == 50
    return cells


W1 = np.zeros((32, 400))
b1 = np.zeros(32)
W2 = np.zeros((32, 32))
b2 = np.zeros(32)
W3 = np.zeros((4, 32))
b3 = np.zeros(4)

ROUTE_UNIT = {UP: 0, DOWN: 1, LEFT: 2, RIGHT: 3}
SIDESTEP_UNIT = {UP: 4, DOWN: 5, LEFT: 6, RIGHT: 7}
for r in range(10):
    for c in range(10):
        for d in DIRECTIONS:
            W1[ROUTE_UNIT[d], idx(r, c, ME)] = K_LOOKUP if route(r, c) == d else -K_LOOKUP
            W1[SIDESTEP_UNIT[d], idx(r, c, ME)] = K_LOOKUP if sidestep(r, c) == d else -K_LOOKUP

sensors = []
for start in ((0, 0), (0, 9)):
    for segment in np.array_split(np.array(cycle_from(start)), SEGMENTS_PER_HALF):
        unit = 8 + len(sensors)
        sensors.append(unit)
        for r, c in segment:
            W1[unit, idx(r, c, ME)] = K_SENSOR * GATE
            nr, nc = next_cell(r, c)
            W1[unit, idx(nr, nc, THEIR_WALLS)] += K_SENSOR
            dr, dc = DIRECTIONS[sidestep(r, c)]
            sr, sc = r + dr, c + dc
            if 0 <= sr <= 9 and 0 <= sc <= 9:
                W1[unit, idx(sr, sc, MY_WALLS)] -= 2 * K_SENSOR
                W1[unit, idx(sr, sc, THEIR_WALLS)] -= 2 * K_SENSOR
        b1[unit] = -K_SENSOR * (GATE + 0.5)
assert len(sensors) == 24

# Layer 2. Sensors rest at -1 and at most one fires, since each is gated on a different group of head cells.
for d in DIRECTIONS:
    follow, side = d, 4 + d
    W2[follow, ROUTE_UNIT[d]] = K_LOGIC
    W2[side, SIDESTEP_UNIT[d]] = K_LOGIC
    for unit in sensors:
        W2[follow, unit] = -K_LOGIC
        W2[side, unit] = K_LOGIC
    b2[follow] = -K_LOGIC * len(sensors)
    b2[side] = K_LOGIC * (len(sensors) - 2)
    W3[d, follow] = C
    W3[d, side] = C

assert W1.size + b1.size + W2.size + b2.size + W3.size + b3.size == 14_020

path = "weights/attempt_3.npz"
np.savez(path, W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)
digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
print(digest, path)
print("nonzero weights:", sum(int(np.count_nonzero(a)) for a in (W1, b1, W2, b2, W3, b3)))
