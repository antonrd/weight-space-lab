"""Trace Walled In attempt 2 and the flood-fill network on real positions. Every number here comes from the weights files."""
import json
import sys

import numpy as np

from trace_common import ROOT, fired, layers, probabilities, save

GAME = ROOT / "games" / "walled-in"
sys.path[:0] = [str(GAME), str(GAME / "flood")]

from lab import network  # noqa: E402

import flood_network as fn  # noqa: E402
import game  # noqa: E402
import opponents  # noqa: E402

ACTIONS = ["up", "down", "left", "right"]
ME, OPP, MY_WALLS, THEIR_WALLS = 0, 1, 2, 3


def cell_list(mask):
    return [[int(r), int(c)] for r, c in np.argwhere(mask)]


def board(g):
    return {"me": list(g.me), "them": list(g.them), "my_walls": cell_list(g.my_walls), "their_walls": cell_list(g.their_walls)}


# ---- Attempt 2, the 32-unit network


def small_tables(weights):
    W1 = weights["W1"]
    me = W1[:, ME::4].reshape(32, 10, 10)
    theirs = W1[:, THEIR_WALLS::4].reshape(32, 10, 10)
    route = np.argmax(me[0:4], axis=0)
    sidestep = np.argmax(me[4:8], axis=0)
    sensors = []
    for unit in range(8, 32):
        sensors.append(
            {"unit": unit, "head": cell_list(me[unit] > 0), "watch": cell_list(theirs[unit] > 0)}
        )
    return {"route": route.tolist(), "sidestep": sidestep.tolist(), "sensors": sensors}


def small_trace(weights, g):
    out = layers(weights, g.state())
    active = [u for u in fired(out["h1"])]
    return {
        **board(g),
        "route_units": [ACTIONS[u] for u in active if u < 4],
        "sidestep_units": [ACTIONS[u - 4] for u in active if 4 <= u < 8],
        "sensors": [u for u in active if u >= 8],
        "fired2": fired(out["h2"]),
        "logits": [float(v) for v in out["logits"]],
        "probabilities": [float(v) for v in probabilities(out["logits"])],
        "action": ACTIONS[int(np.argmax(out["logits"]))],
    }


def small_play(weights, seed, opponent):
    g = game.Game(seed, opponents.OPPONENTS[opponent])
    rng = np.random.default_rng([seed, 1])
    rows, result, step = [], None, 0
    while result is None:
        row = small_trace(weights, g)
        row["step"] = step
        rows.append(row)
        result = g.step(network.sample_action(weights, g.state(), rng))
        step += 1
    return rows, result


# ---- The flood-fill network


def binary_string(values):
    return "".join("1" if v > 0 else "0" for v in np.asarray(values).reshape(-1))


def flood_trace(w, g):
    """The same calculation as flood_network.run, keeping every step of the fill."""
    x = g.state()
    inputs = fn.board(x)
    free = fn.pad(fn.conv([inputs[fn.MY_WALLS], inputs[fn.THEIR_WALLS]], w["w_free"], w["b_free"]), -1.0)
    start = np.stack([fn.conv([inputs[fn.ME], free], w["w_start"][a], w["b_start"][a]) for a in range(4)])
    start_padded = fn.pad(start, -1.0)
    opp_start = fn.conv([inputs[fn.OPPONENT], free, start_padded], w["w_opp_start"], w["b_opp_start"])
    head_on = fn.conv([inputs[fn.OPPONENT], start_padded], w["w_head_on"], w["b_head_on"])

    frames = [[{"mine": binary_string(start[a]), "theirs": binary_string(opp_start[a])}] for a in range(4)]
    mine, theirs = start_padded, fn.pad(opp_start, -1.0)
    first_mine = None
    for step in range(w["steps"]):
        next_mine = fn.conv([mine, theirs, free], w["w_mine"], w["b_mine"])
        next_theirs = fn.conv([theirs, mine, free], w["w_theirs"], w["b_theirs"])
        mine, theirs = fn.pad(next_mine, -1.0), fn.pad(next_theirs, -1.0)
        if step == 0:
            first_mine = next_mine
        for a in range(4):
            frame = {"mine": binary_string(next_mine[a]), "theirs": binary_string(next_theirs[a])}
            if frame != frames[a][-1]:
                frames[a].append(frame)

    def count(maps):
        return ((maps + 1) / 2).sum(axis=(-1, -2)).round().astype(int).tolist()

    z = fn.logits(w, x)
    assert np.allclose(z, sum(wo * m.sum(axis=(-1, -2)) for wo, m in zip(w["w_output"], (start, head_on, first_mine, mine[..., 1:-1, 1:-1], theirs[..., 1:-1, 1:-1]))))
    scale = w["w_output"][3] * 2  # Back from logits to cells.
    score = (z - z.max()) / scale
    return {
        **board(g),
        "frames": frames,
        "start": count(start),
        "head_on": count(head_on),
        "first_mine": count(first_mine),
        "last_mine": count(mine[..., 1:-1, 1:-1]),
        "last_theirs": count(theirs[..., 1:-1, 1:-1]),
        "below_best": [float(v) for v in score],
        "probabilities": [float(v) for v in probabilities(z)],
        "action": ACTIONS[int(np.argmax(z))],
    }


def flood_play(w, seed, opponent):
    g = game.Game(seed, opponents.OPPONENTS[opponent])
    rng = np.random.default_rng([seed, 1])
    rows, result, step = [], None, 0
    while result is None:
        row = flood_trace(w, g)
        row["step"] = step
        rows.append(row)
        result = g.step(fn.sample_action(w, g.state(), rng))
        step += 1
    return rows, result


def kernel_grid(kernel):
    return np.round(kernel, 3).tolist()


def main():
    replays = json.loads((GAME / "replay" / "replays.json").read_text())

    # Attempt 2: a game against the space seeker, with a sensor firing and the crash that ends it.
    small = network.load(GAME / "weights" / "attempt_2.npz", game.INPUTS, game.ACTIONS)
    tables = small_tables(small)
    best = None
    for seed in range(5_000_000, 5_000_400):
        rows, result = small_play(small, seed, "space_seeker")
        firing = [r for r in rows if r["sensors"]]
        following = [r for r in rows if not r["sensors"] and r["step"] > 2]
        if firing and following and result == 0.0 and len(rows) > 12 and firing[0]["step"] > 5:
            best = (seed, rows, result, following[0], firing[0])
            break
    seed, rows, result, follow, sensed = best
    last = rows[-1]
    save(
        "walled",
        {
            "seed": seed,
            "tables": tables,
            "positions": [
                {"title": "Nothing nearby, so it follows the route", **follow},
                {"title": "A sensor fires, so it sidesteps", **sensed},
                {"title": "The last move, into a wall it can't see", **last},
            ],
            "total": int(sum(small[k].size for k in small)),
            "nonzero": int(sum(np.count_nonzero(small[k]) for k in small)),
        },
    )
    print("attempt 2 seed", seed, "result", result, "length", len(rows), follow["action"], sensed["action"], sensed["sensors"], last["action"])

    # Flood-fill: positions from attempt 2's games, plus the kernels of every version.
    flood_dir = GAME / "flood" / "weights"
    w = fn.load(flood_dir / "attempt_2.npz")
    w1 = fn.load(flood_dir / "attempt_1.npz")
    ppo = fn.load(flood_dir / "ppo_seed1.npz")
    positions = {}
    for seed in range(5_000_000, 5_000_400):
        rows, result = flood_play(w, seed, "space_seeker")
        for r in rows:
            alive = sum(r["start"])
            if "open" not in positions and r["step"] == 3:
                positions["open"] = {"title": "Early in the game, the board is contested", "seed": seed, **r}
            contested = [a for a in range(4) if r["head_on"][a] and r["start"][a]]
            if "head_on" not in positions and contested and alive >= 2:
                chosen = ACTIONS.index(r["action"])
                territory = [r["last_mine"][a] - r["last_theirs"][a] for a in range(4)]
                if chosen not in contested and any(territory[a] > territory[chosen] for a in contested):
                    positions["head_on"] = {"title": "It gives up a better cell to avoid a head-on crash", "seed": seed, **r}
            if "split" not in positions and r["step"] > 8 and alive >= 2:
                spans = [
                    r["frames"][a][-1] for a in range(4) if r["start"][a]
                ]
                disjoint = all(
                    not any(m == "1" and t == "1" for m, t in zip(f["mine"], f["theirs"])) for f in spans
                )
                totals = {r["last_mine"][a] for a in range(4) if r["start"][a]}
                if disjoint and len(totals) == 1 and len(set(r["first_mine"][a] for a in range(4) if r["start"][a])) > 1:
                    positions["split"] = {"title": "Equal room either way, so the tie-break decides", "seed": seed, **r}
        if len(positions) == 3:
            break
    assert len(positions) == 3, list(positions)
    save(
        "flood",
        {
            "positions": [positions["open"], positions["head_on"], positions["split"]],
            "kernels": {
                "mine": kernel_grid(w["w_mine"]),
                "mine_bias": float(w["b_mine"]),
                "ppo_mine": kernel_grid(ppo["w_mine"]),
                "ppo_mine_bias": float(ppo["b_mine"]),
            },
            "output": {"attempt_1": w1["w_output"].tolist(), "attempt_2": w["w_output"].tolist(), "ppo": np.round(ppo["w_output"], 4).tolist()},
            "total": fn.weight_count(),
            "nonzero": int(sum(np.count_nonzero(w[k]) for k in fn.SHAPES)),
            "tournament": json.loads((GAME / "results" / "tournament.json").read_text())["matches"],
        },
    )
    for key, p in positions.items():
        print(key, "seed", p["seed"], "step", p["step"], p["action"], "start", p["start"], "head_on", p["head_on"], "mine", p["last_mine"], "theirs", p["last_theirs"], "first", p["first_mine"], "below", [round(v, 2) for v in p["below_best"]])


if __name__ == "__main__":
    main()
