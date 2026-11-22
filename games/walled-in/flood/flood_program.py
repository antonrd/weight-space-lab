"""Flood-fill attempt 2's algorithm written as an ordinary program, with no weights. Run from this directory or its parent.

It implements the move rule described in `write_weights_2.py` with true/false board maps and cell counts. It was written
from that description, not from the weights, and it never runs the network. If the weights implement the rule exactly, this
program and the network choose the same moves.

For each of the 4 moves:
- target: my head's next cell. The move is safe if the target is on the board and free (no wall, no head).
- head_on: the target is next to the opponent's head, so a head-on crash is possible.
- spread: my area starts at the target, the opponent's at the free cells next to their head other than my target. Each
  step, a free cell joins an area if it has a neighbour in that area and the other area didn't already hold it. Both areas
  grow at once, so a cell reached by both on the same step goes in both. The network repeats this 30 times. The uncapped
  variant (steps=None) repeats it until nothing changes.
- score, in cells: 1000 if safe, minus 80 if a head-on is possible, minus my area after one step (a tie-break that prefers
  tight spaces), plus my final area, minus the opponent's final area.

Logits are 20 times the score, and the move is sampled exactly as `flood_network.sample_action` samples it.
"""
import numpy as np

SIZE = 10
ME, OPPONENT, MY_WALLS, THEIR_WALLS = 0, 1, 2, 3
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
STEPS = 30
BETA = 20.0
NOT_CRASHING = 1000.0
HEAD_ON_PENALTY = 80.0
HUG_TIE_BREAK = 1.0


def has_neighbour_in(area):
    """True where at least one of the four neighbouring cells is in the area."""
    out = np.zeros_like(area)
    out[1:, :] |= area[:-1, :]
    out[:-1, :] |= area[1:, :]
    out[:, 1:] |= area[:, :-1]
    out[:, :-1] |= area[:, 1:]
    return out


def spread(mine, theirs, free, steps):
    """Grow both areas at once. Returns my area's size after one step, then both final sizes."""
    first = None
    step = 0
    while steps is None or step < steps:
        grow_mine = free & ~theirs & has_neighbour_in(mine)
        grow_theirs = free & ~mine & has_neighbour_in(theirs)
        new_mine, new_theirs = mine | grow_mine, theirs | grow_theirs
        if first is None:
            first = int(new_mine.sum())
        if steps is None and np.array_equal(new_mine, mine) and np.array_equal(new_theirs, theirs):
            break
        mine, theirs = new_mine, new_theirs
        step += 1
    return first, int(mine.sum()), int(theirs.sum())


def scores(x, steps=STEPS):
    """The score of each move, in cells."""
    grid = x.reshape(SIZE, SIZE, 4) > 0
    free = ~(grid[:, :, MY_WALLS] | grid[:, :, THEIR_WALLS])
    me = tuple(int(v) for v in np.argwhere(grid[:, :, ME])[0])
    them = tuple(int(v) for v in np.argwhere(grid[:, :, OPPONENT])[0])
    next_to_them = np.zeros((SIZE, SIZE), dtype=bool)
    next_to_them[them] = True
    next_to_them = has_neighbour_in(next_to_them)

    result = []
    for dr, dc in MOVES:
        target = (me[0] + dr, me[1] + dc)
        safe = 0 <= target[0] < SIZE and 0 <= target[1] < SIZE and bool(free[target])
        mine = np.zeros((SIZE, SIZE), dtype=bool)
        if safe:
            mine[target] = True
        theirs = free & next_to_them & ~mine
        head_on = safe and bool(next_to_them[target])
        first, last_mine, last_theirs = spread(mine, theirs, free, steps)
        result.append(
            NOT_CRASHING * safe - HEAD_ON_PENALTY * head_on - HUG_TIE_BREAK * first + last_mine - last_theirs
        )
    return np.array(result)


def logits(x, steps=STEPS):
    return BETA * scores(x, steps)


def sample_action(x, rng, steps=STEPS):
    z = logits(x, steps)
    z = z - z.max()
    p = np.exp(z)
    return int(np.searchsorted(np.cumsum(p), rng.random() * p.sum()))
