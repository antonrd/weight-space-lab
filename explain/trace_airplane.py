"""Trace Airplane attempt 6 on real positions, for the explanation page. Every number here comes from the weights file."""
import json
import sys

import numpy as np

from trace_common import ROOT, fired, layers, probabilities, save

GAME = ROOT / "games" / "airplane"
sys.path.insert(0, str(GAME))

from lab import network  # noqa: E402

import game  # noqa: E402

K_COMPARE = 8.0
weights = network.load(GAME / "weights" / "attempt_6.npz", game.INPUTS, game.ACTIONS)
W1, W2, W3 = weights["W1"], weights["W2"], weights["W3"]
ACTIONS = ["stay", "left", "right"]


def comparison_units(column):
    """Layer 1 units for a plane column, as (name, unit)."""
    if column == 0:
        return [("right > stay", 0)]
    if column == 9:
        return [("left > stay", 25)]
    first = 1 + 3 * (column - 1)
    return [("left > stay", first), ("right > stay", first + 1), ("left > right", first + 2)]


def gate_units(column):
    if column == 0:
        return [("go right", 0)]
    if column == 9:
        return [("go left", 17)]
    first = 1 + 2 * (column - 1)
    return [("go left", first), ("go right", first + 1)]


# The names above must agree with the weights, not just with the writing script.
for column in range(10):
    for name, unit in comparison_units(column):
        assert W1[unit, (9 * 10 + column) * 3 + game.PLANE] == 8e9, (column, name)
        others = [W1[unit, (9 * 10 + c) * 3 + game.PLANE] for c in range(10) if c != column]
        assert not np.any(others)
    for name, unit in gate_units(column):
        action = game.LEFT if name == "go left" else game.RIGHT
        assert W3[action, unit] == 10.0 and W3[game.STAY, unit] == -10.0


def contributions(unit, g):
    """Which objects on the board feed this comparison, in score units."""
    found = []
    for row in range(game.PLANE_ROW):
        for column in range(game.SIZE):
            if g.red[row, column]:
                w = W1[unit, (row * 10 + column) * 3 + game.RED] / K_COMPARE
                if w:
                    found.append({"kind": "red", "row": row, "column": column, "value": float(w)})
            if g.green[row, column]:
                w = W1[unit, (row * 10 + column) * 3 + game.GREEN] / K_COMPARE
                if w:
                    found.append({"kind": "green", "row": row, "column": column, "value": float(w)})
    return found


def trace(g):
    x = g.state()
    out = layers(weights, x)
    comparisons = []
    for name, unit in comparison_units(g.plane):
        margin = float(out["raw1"][unit] / K_COMPARE)  # Score difference minus 0.5, since the gate cancels.
        row7 = [c for c in contributions(unit, g) if c["row"] == 7]
        comparisons.append(
            {
                "name": name,
                "unit": unit,
                "difference": margin + 0.5,
                "fires": bool(out["h1"][unit] > 0),
                "objects": contributions(unit, g),
                "without_row_7": margin + 0.5 - sum(c["value"] for c in row7 if c["kind"] == "red"),
            }
        )
    gates = [{"name": name, "unit": unit, "fires": bool(out["h2"][unit] > 0)} for name, unit in gate_units(g.plane)]
    return {
        "plane": g.plane,
        "red": [[int(r), int(c)] for r, c in np.argwhere(g.red)],
        "green": [[int(r), int(c)] for r, c in np.argwhere(g.green)],
        "fired1": fired(out["h1"]),
        "fired2": fired(out["h2"]),
        "comparisons": comparisons,
        "gates": gates,
        "logits": [float(v) for v in out["logits"]],
        "probabilities": [float(v) for v in probabilities(out["logits"])],
        "action": ACTIONS[int(np.argmax(out["logits"]))],
    }


def play(seed):
    g = game.Game(seed)
    rng = np.random.default_rng([seed, 1])
    rows, done, step = [], False, 0
    while not done and step < game.STEP_CAP:
        row = trace(g)
        row["step"] = step
        rows.append(row)
        reward, done = g.step(network.sample_action(weights, g.state(), rng))
        step += 1
    return rows


def main():
    replay = json.loads((GAME / "replay" / "replays.json").read_text())["attempt6"]
    rows = play(replay["seed"])
    assert len(rows) == replay["steps"]

    def by_step(row):
        return row["step"] > 20

    # A red about to land on the plane's own column, so it must move.
    dodge = next(r for r in rows if by_step(r) and [8, r["plane"]] in r["red"] and r["action"] != "stay")
    # No red anywhere close, and a green pulls the plane sideways.
    collect = next(
        r for r in rows
        if by_step(r) and r["action"] != "stay"
        and not any(row >= 6 and abs(column - r["plane"]) <= 2 for row, column in r["red"])
        and any(row >= 6 for row, column in r["green"])
    )

    # The repeat rule at work: row 7's reds change the answer on the right-versus-stay comparison.
    def repeat_case(r):
        for c in r["comparisons"]:
            if c["name"] == "right > stay" and c["difference"] < 1 <= c["without_row_7"]:
                return any(o["row"] == 7 and o["column"] == r["plane"] + 2 for o in c["objects"])
        return False

    repeat = next(r for r in rows if by_step(r) and repeat_case(r))
    idle = next(r for r in rows if by_step(r) and r["action"] == "stay" and not r["green"] and r["step"] != dodge["step"]) if any(
        by_step(r) and r["action"] == "stay" and not r["green"] for r in rows
    ) else next(r for r in rows if by_step(r) and r["action"] == "stay")

    columns = []
    for column in range(10):
        units = []
        for name, unit in comparison_units(column):
            units.append(
                {
                    "name": name,
                    "unit": unit,
                    "red": (W1[unit, game.RED :: 3][:90] / K_COMPARE).reshape(9, 10).tolist(),
                    "green": (W1[unit, game.GREEN :: 3][:90] / K_COMPARE).reshape(9, 10).tolist(),
                }
            )
        columns.append(units)

    used1 = int(np.count_nonzero(np.abs(W1).sum(1)))
    used2 = int(np.count_nonzero(np.abs(W2).sum(1)))
    save(
        "airplane",
        {
            "seed": replay["seed"],
            "positions": [
                {"title": "A red is about to land on the plane", **dodge},
                {"title": "A green pulls the plane sideways", **collect},
                {"title": "A repeated move would be dangerous", **repeat},
                {"title": "Nothing worth moving for", **idle},
            ],
            "columns": columns,
            "used1": used1,
            "used2": used2,
            "total": int(sum(weights[k].size for k in weights)),
            "nonzero": int(sum(np.count_nonzero(weights[k]) for k in weights)),
        },
    )
    for name, p in (("dodge", dodge), ("collect", collect), ("repeat", repeat), ("idle", idle)):
        print(name, "step", p["step"], "plane", p["plane"], "action", p["action"], [(c["name"], c["difference"], c["fires"]) for c in p["comparisons"]])


if __name__ == "__main__":
    main()
