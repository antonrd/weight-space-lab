"""Fixed opponents for Walled In, in rough order of strength. Each sees the board from its own side.

Signature: opponent(occupied, own_head, enemy_head, rng) -> action. Ties are broken at random, and with no safe
move each takes a random one.
"""
from collections import deque

from game import ACTIONS, SIZE, moved, on_board


def safe_actions(occupied, head):
    result = []
    for action in range(ACTIONS):
        cell = moved(head, action)
        if on_board(cell) and not occupied[cell]:
            result.append(action)
    return result


def distances(occupied, start):
    """Moves needed from start to each free cell. The start itself may be occupied."""
    seen = [[-1] * SIZE for _ in range(SIZE)]
    seen[start[0]][start[1]] = 0
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        d = seen[cell[0]][cell[1]] + 1
        for action in range(ACTIONS):
            r, c = moved(cell, action)
            if 0 <= r < SIZE and 0 <= c < SIZE and not occupied[r, c] and seen[r][c] < 0:
                seen[r][c] = d
                queue.append((r, c))
    return seen


def pick_best(rng, scored):
    best = max(score for _, score in scored)
    choices = [action for action, score in scored if score == best]
    return int(choices[rng.integers(len(choices))])


def wanderer(occupied, head, enemy, rng):
    """Any safe move, at random."""
    options = safe_actions(occupied, head) or list(range(ACTIONS))
    return int(options[rng.integers(len(options))])


def space_seeker(occupied, head, enemy, rng):
    """The safe move with the most cells reachable afterwards."""
    options = safe_actions(occupied, head)
    if not options:
        return int(rng.integers(ACTIONS))
    scored = []
    for action in options:
        cell = moved(head, action)
        seen = distances(occupied, cell)
        scored.append((action, sum(d > 0 for row in seen for d in row)))
    return pick_best(rng, scored)


def territory_player(occupied, head, enemy, rng):
    """The safe move with the largest lead in cells it would reach before the enemy, plus a little total space."""
    options = safe_actions(occupied, head)
    if not options:
        return int(rng.integers(ACTIONS))
    scored = []
    for action in options:
        cell = moved(head, action)
        occupied[cell] = True
        mine = distances(occupied, cell)
        theirs = distances(occupied, enemy)
        occupied[cell] = False
        lead, reachable = 0, 0
        for r in range(SIZE):
            for c in range(SIZE):
                a, b = mine[r][c], theirs[r][c]
                if a > 0:
                    reachable += 1
                if a > 0 and (b <= 0 or a < b):
                    lead += 1
                elif b > 0 and (a <= 0 or b < a):
                    lead -= 1
        scored.append((action, 100 * lead + reachable))
    return pick_best(rng, scored)


OPPONENTS = {"wanderer": wanderer, "space_seeker": space_seeker, "territory_player": territory_player}
