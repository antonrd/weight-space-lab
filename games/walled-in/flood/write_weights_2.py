"""Assisted attempt 2: attempt 1 with a much larger head-on penalty and a stronger tie-break. Only the output weights change.

Diagnosis of attempt 1: when the heads separate with the network holding more room it nearly always wins, and games that
never separate end in a head-on draw, 25% of games against the wanderer and 32% against the space seeker. A penalty of 5
cells rarely changes the move, since the alternative often costs far more. On diagnostic seeds, a penalty of 80 scored best
overall. It gives up some territory-player draws, and from about 120 the network always gives way and that score collapses.
A tie-break of 1 per cell scored slightly better than 0.25, and turning it off scored worse.

This script imports only NumPy and hashlib, and nothing here runs the network.

Each unit below is written as a threshold on 0/1 values: it fires if the weighted sum reaches the threshold, with a margin
of 0.5 either way. Input channels are already 0 or 1. Hidden channels are -1 or 1, so a weight w on one becomes w/2 on the
activation plus w/2 on the bias, and -1 padding beyond the board then counts as 0. GAIN makes each tanh saturate.

Move idea: for each of the 4 moves, compare who would reach more of the board first.
- free: the cell has no wall. Wall channels include both heads.
- start[a]: move a's target cell, if it's free. An edge or wall leaves the map empty.
- opp_start[a]: free cells next to the opponent's head, except my target. Both players move at once, so these share my
  target's arrival time, and if the opponent enters my target the game ends rather than the opponent's area growing.
- head_on[a]: my target is next to the opponent's head, so a head-on crash is possible.
- spread: a cell joins my map if it's already in it, or it's free, not yet in the opponent's map and has a neighbour in my
  map. The opponent's map follows the same rule. A cell reached by both on the same step goes in both maps, so it
  cancels in the count. Blocking spread at claimed cells can't change the result: a cell reached only through the
  opponent's area would be closer to the opponent anyway.
- steps: 30 repeats reach nearly any cell on a 10x10 board, though a long winding corridor could be undercounted.

Move score, in cells: my last map minus the opponent's, minus HEAD_ON_PENALTY if a head-on is possible, plus a large bonus
for not crashing, minus HUG_TIE_BREAK per cell in my first spread. That last term prefers targets with fewer free
neighbours, which should fill space with less waste once the players are separated, and it can now outweigh a small territory difference.
Logits are BETA times the score, so a one-cell lead is near certain, and exact ties are broken at random by sampling.
"""
import hashlib

import numpy as np

GAIN = 20.0
STEPS = 30
BETA = 20.0
NOT_CRASHING = 1000.0
HEAD_ON_PENALTY = 80.0
HUG_TIE_BREAK = 1.0

CENTRE = (1, 1)
NEIGHBOURS = [(0, 1), (2, 1), (1, 0), (1, 2)]
# A move's target reads my head from the opposite side: moving up, the target's head is one row below it.
HEAD_OFFSET = {0: (2, 1), 1: (0, 1), 2: (1, 2), 3: (1, 0)}


def binary(kernel, channel, position, weight):
    """A weight on a 0/1 input channel."""
    kernel[(channel, *position)] += GAIN * weight
    return 0.0


def active(kernel, channel, position, weight):
    """A weight on a -1/1 hidden channel. Returns the amount to add to the bias."""
    kernel[(channel, *position)] += GAIN * weight / 2
    return GAIN * weight / 2


# free: 0.5 - my wall - their wall >= 0.
w_free = np.zeros((2, 3, 3))
b_free = 0.5 * GAIN
binary(w_free, 0, CENTRE, -1.0)
binary(w_free, 1, CENTRE, -1.0)

# start[a], from (my head, free): head one cell back + free >= 1.5.
w_start = np.zeros((4, 2, 3, 3))
b_start = np.zeros(4)
for action in range(4):
    binary(w_start[action], 0, HEAD_OFFSET[action], 1.0)
    b_start[action] = active(w_start[action], 1, CENTRE, 1.0) - 1.5 * GAIN

# opp_start, from (opponent's head, free, start): neighbouring head + free - 2 * my target >= 1.5.
w_opp_start = np.zeros((3, 3, 3))
for position in NEIGHBOURS:
    binary(w_opp_start, 0, position, 1.0)
b_opp_start = active(w_opp_start, 1, CENTRE, 1.0) + active(w_opp_start, 2, CENTRE, -2.0) - 1.5 * GAIN

# head_on, from (opponent's head, start): neighbouring head + my target >= 1.5.
w_head_on = np.zeros((2, 3, 3))
for position in NEIGHBOURS:
    binary(w_head_on, 0, position, 1.0)
b_head_on = active(w_head_on, 1, CENTRE, 1.0) - 1.5 * GAIN


def spread():
    """From (own map, other map, free): 8 * own + own neighbours + 4 * free - 4 * other >= 4.5.

    Already in the map: at least 8 + 4 - 4 = 8. Free, unclaimed, one neighbour: 1 + 4 = 5. Claimed: at most 4 + 4 - 4 = 4.
    Not free: at most 4. Each case clears or misses 4.5 by at least 0.5.
    """
    kernel = np.zeros((3, 3, 3))
    bias = active(kernel, 0, CENTRE, 8.0)
    for position in NEIGHBOURS:
        bias += active(kernel, 0, position, 1.0)
    bias += active(kernel, 1, CENTRE, -4.0)
    bias += active(kernel, 2, CENTRE, 4.0)
    return kernel, bias - 4.5 * GAIN


w_mine, b_mine = spread()
w_theirs, b_theirs = spread()

# Output, on summed activations: a sum over 100 cells of (x + 1) / 2 is a cell count, and the constants are equal for every
# move, so they're left out. Order: start, head_on, first mine, last mine, last opponent's.
w_output = BETA / 2 * np.array([NOT_CRASHING, -HEAD_ON_PENALTY, -HUG_TIE_BREAK, 1.0, -1.0])

path = "weights/attempt_2.npz"
np.savez(
    path,
    w_free=w_free,
    b_free=b_free,
    w_start=w_start,
    b_start=b_start,
    w_opp_start=w_opp_start,
    b_opp_start=b_opp_start,
    w_head_on=w_head_on,
    b_head_on=b_head_on,
    w_mine=w_mine,
    b_mine=b_mine,
    w_theirs=w_theirs,
    b_theirs=b_theirs,
    w_output=w_output,
    steps=STEPS,
)
digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
print(digest, path)
