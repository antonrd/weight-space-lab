"""Analyse the PPO-trained 32-unit Walled In network: its weights, how it plays, and where it crashes. Run from this directory.

Prints weight norms per input channel and unit, a probe of where it moves on an otherwise empty board, how its games end against
itself and the fixed opponents, and how concentrated its avoidable crashes are in self-play. Self-play uses the tournament's
rotated second seat. All games here use development seeds (9,000,000 onward), never the tournament's (8,000,000 onward).
"""
import sys
from collections import Counter
from pathlib import Path
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB))
import numpy as np
from lab import network
import game, opponents, tournament

np.set_printoptions(precision=2, suppress=True, linewidth=160)
w = network.load(LAB / "weights/ppo_seed1.npz", game.INPUTS, game.ACTIONS)
W1, b1, W2, b2, W3, b3 = (w[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
ch = W1.reshape(32, 10, 10, 4)
print("== weight norms per channel (me, opp, my walls, their walls), summed over units")
print(np.sqrt((ch ** 2).sum(axis=(0, 1, 2))))
print("== per unit: norm by channel, |W2 column|, bias")
for u in range(32):
    print(u, np.sqrt((ch[u] ** 2).sum(axis=(0, 1))), round(float(np.linalg.norm(W2[:, u])), 2), round(float(b1[u]), 2))
print("== W3 (actions x 32 h2 units) norms per h2 unit:", np.linalg.norm(W3, axis=0))
print("b3", b3)

# Probe: only the two heads on the board, each head cell also a wall. Does it head towards the opponent?
def state(me, them, my_walls=(), their_walls=()):
    x = np.zeros(400)
    x[(me[0] * 10 + me[1]) * 4 + 0] = 1
    x[(them[0] * 10 + them[1]) * 4 + 1] = 1
    for c in list(my_walls) + [me]:
        x[(c[0] * 10 + c[1]) * 4 + 2] = 1
    for c in list(their_walls) + [them]:
        x[(c[0] * 10 + c[1]) * 4 + 3] = 1
    return x

toward = total = 0
off_board = 0
for mr in range(10):
    for mc in range(10):
        for tr in range(10):
            for tc in range(10):
                if (mr, mc) == (tr, tc):
                    continue
                z = network.logits(w, state((mr, mc), (tr, tc)))
                a = int(np.argmax(z))
                nr, nc = game.moved((mr, mc), a)
                if not game.on_board((nr, nc)):
                    off_board += 1
                d0 = abs(mr - tr) + abs(mc - tc)
                d1 = abs(nr - tr) + abs(nc - tc)
                total += 1
                toward += d1 < d0
print(f"== probe: empty board, argmax move reduces distance to opponent in {toward/total:.1%} of {total} positions; goes off board in {off_board/total:.2%}")

# Real games: self-play and against the fixed opponents, how do games end, and does it walk into walls when a safe move exists?
def classify(g, head, action, other_target):
    cell = game.moved(head, action)
    if not game.on_board(cell): return "edge"
    if cell == other_target: return "head-on"
    if g.occupied()[cell]: return "wall"
    return None

for name in ("self", "wanderer", "space_seeker", "territory_player"):
    endings = Counter(); avoidable = 0; lengths = []
    for i in range(300):
        seed = 9_500_000 + i
        g = game.Game(seed, opponents.OPPONENTS.get(name))
        rngs = [np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])]
        r, steps = None, 0
        while r is None:
            s = g.state()
            a = network.sample_action(w, s, rngs[0])
            if name == "self":
                b = tournament.ROTATED_ACTION[network.sample_action(w, tournament.view(s, 1), rngs[1])]
            else:
                b = g.opponent(g.occupied(), g.them, g.me, g.rng)
            mine, theirs = game.moved(g.me, a), game.moved(g.them, b)
            me_r, them_r = classify(g, g.me, a, theirs), classify(g, g.them, b, mine)
            if me_r in ("edge", "wall") and opponents.safe_actions(g.occupied(), g.me):
                avoidable += 1
            r = g.resolve(a, b); steps += 1
        lengths.append(steps)
        endings[(me_r or "ok") + " / " + (them_r or "ok")] += 1
    print(f"== {name}: mean moves {np.mean(lengths):.1f}, own crash with a safe move available {avoidable}/300")
    print("   ", endings.most_common(6))

# How concentrated are the avoidable crashes in self-play?
NAMES = "UDLR"

fatal = Counter(); distinct = set(); entropies = []
for i in range(1000):
    seed = 9_000_000 + i  # Development seeds, separate from the tournament's 8,000,000 onward.
    g = game.Game(seed, None)
    rngs = [np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])]
    r, moves = None, []
    while r is None:
        s = g.state()
        z = network.logits(w, s); p = np.exp(z - z.max()); p /= p.sum()
        entropies.append(float(-(p * np.log(p + 1e-12)).sum()))
        a = network.sample_action(w, s, rngs[0])
        b = tournament.ROTATED_ACTION[network.sample_action(w, tournament.view(s, 1), rngs[1])]
        target = game.moved(g.me, a)
        crash = (not game.on_board(target)) or g.occupied()[target]
        if crash and opponents.safe_actions(g.occupied(), g.me):
            fatal[(g.me, NAMES[a])] += 1
        moves.append((a, b))
        r = g.resolve(a, b)
    distinct.add(str(moves))
print("distinct self-play games", len(distinct), "of 1000; mean policy entropy", round(np.mean(entropies), 3), "(max 1.386)")
total = sum(fatal.values())
top = fatal.most_common(40)
print("avoidable crashes by the first seat", total)
cum = 0
for k, (key, n) in enumerate(top, 1):
    cum += n
    if k in (1, 4, 8, 12, 16, 24, 32, 40): print(f"top {k} (cell, move) pairs cover {cum}/{total} = {cum/total:.0%}")
print(top[:16])
