"""Edit the PPO-trained 32-unit Walled In network by hand, so it avoids the crashes it makes most often. Run from this directory.

The original network (../weights/ppo_seed1.npz) never checks whether the cell ahead is free, and it's nearly deterministic. So
its avoidable crashes, the ones made while a safe move existed, happen in only a few places. This script:

1. Plays the original against itself on development seeds (9,000,000 onward), and counts the (head cell, move) pairs behind
   its avoidable crashes. The tournament's own seeds (8,000,000 onward) are never used here.
2. Ranks units by how much they matter: how much each unit's output varies across those games, times the size of its
   outgoing weights. The least important layer 1 and layer 2 units are freed by replacing them with their average value,
   which moves their effect into the next layer's biases.
3. Rewrites the freed layer 1 units as exact checks, one per fatal pair: "my head is on this cell and the cell ahead has a
   wall". Each freed layer 2 unit becomes a relay for one direction that fires if any of that direction's checks fires and
   lowers that move's logit by 40, enough to rule it out.

Every other weight stays as PPO left it. Usage: edit.py <number of fatal pairs to fix> <output name> [control]
With "control", the same units are freed but left unused, which shows what freeing them costs on its own.
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from lab import network  # noqa: E402

import game  # noqa: E402
import opponents  # noqa: E402
import tournament  # noqa: E402

ORIGINAL = HERE.parent / "weights" / "ppo_seed1.npz"
DEV_SEED = 9_000_000
DEV_GAMES = 1000
GATE = 10.0
RELAY = 5.0
VETO = 20.0  # The relay sits at -1 when off. -VETO * (h + 1) gives 0 when off and -40 when on.
NAMES = "UDLR"


def self_play_states(weights):
    """States and activations from the original playing itself, plus its avoidable crashes."""
    fatal, h1s, h2s = Counter(), [], []
    for i in range(DEV_GAMES):
        seed = DEV_SEED + i
        g = game.Game(seed, None)
        rngs = [np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])]
        result = None
        while result is None:
            state = g.state()
            for x in (state, tournament.view(state, 1)):
                h1 = np.tanh(weights["W1"] @ x + weights["b1"])
                h1s.append(h1)
                h2s.append(np.tanh(weights["W2"] @ h1 + weights["b2"]))
            a = network.sample_action(weights, state, rngs[0])
            b = tournament.ROTATED_ACTION[network.sample_action(weights, tournament.view(state, 1), rngs[1])]
            for head, action in ((g.me, a), (g.them, b)):
                target = game.moved(head, action)
                crash = not game.on_board(target) or g.occupied()[target]
                if crash and opponents.safe_actions(g.occupied(), head) and game.on_board(target):
                    # Record in the network's own view: the second seat's board is rotated by 180 degrees.
                    if head == g.them:
                        head = (9 - head[0], 9 - head[1])
                        action = tournament.ROTATED_ACTION.index(action)
                    fatal[(head, action)] += 1
            result = g.resolve(a, b)
    return fatal, np.array(h1s), np.array(h2s)


def main():
    count, name = int(sys.argv[1]), sys.argv[2]
    control = len(sys.argv) > 3 and sys.argv[3] == "control"
    w = network.load(ORIGINAL, game.INPUTS, game.ACTIONS)
    fatal, h1s, h2s = self_play_states(w)
    pairs = [pair for pair, _ in fatal.most_common(count)]
    covered = sum(fatal[p] for p in pairs)
    print(f"avoidable crashes on development seeds: {sum(fatal.values())}, covered by {len(pairs)} pairs: {covered}")

    directions = sorted({a for _, a in pairs})
    importance1 = h1s.std(axis=0) * np.linalg.norm(w["W2"], axis=0)
    importance2 = h2s.std(axis=0) * np.linalg.norm(w["W3"], axis=0)
    free1 = [int(u) for u in np.argsort(importance1)[: len(pairs)]]
    free2 = [int(u) for u in np.argsort(importance2)[: len(directions)]]
    W1, b1, W2, b2, W3, b3 = (w[k].copy() for k in ("W1", "b1", "W2", "b2", "W3", "b3"))

    # Free the units: their average contribution moves into the next layer's biases.
    for u in free1:
        b2 += W2[:, u] * h1s[:, u].mean()
        W2[:, u] = 0.0
    for v in free2:
        b3 += W3[:, v] * h2s[:, v].mean()
        W3[:, v] = 0.0
        W2[v, :] = 0.0
        b2[v] = 0.0

    # Exact checks: head on this cell, and a wall of either player on the cell ahead.
    for u, (head, action) in zip([] if control else free1, pairs):
        target = game.moved(head, action)
        W1[u, :] = 0.0
        W1[u, (head[0] * 10 + head[1]) * 4 + game.ME] = GATE
        for channel in (game.MY_WALLS, game.THEIR_WALLS):
            W1[u, (target[0] * 10 + target[1]) * 4 + channel] = GATE
        b1[u] = -1.5 * GATE

    # Relays: one per direction, firing if any of its checks fires. Checks rest at -1.
    relay_of = {}
    for v, action in zip([] if control else free2, directions):
        checks = [u for u, (_, a) in zip(free1, pairs) if a == action]
        W2[v, checks] = RELAY
        b2[v] = RELAY * (len(checks) - 1)
        W3[action, v] = -VETO
        b3[action] -= VETO
        relay_of[NAMES[action]] = v

    out = HERE / "weights" / f"{name}.npz"
    np.savez(out, W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)
    record = {
        "pairs": [{"head": list(h), "move": NAMES[a], "crashes": fatal[(h, a)]} for h, a in pairs],
        "freed_layer_1": free1,
        "freed_layer_2": free2,
        "relays": relay_of,
        "avoidable_crashes": sum(fatal.values()),
        "covered": covered,
        "forward_passes": int(len(h1s)),
    }
    (HERE / "results" / f"{name}_build.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
