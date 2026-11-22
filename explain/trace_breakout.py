"""Trace Breakout attempt 4 on real positions, for the explanation page. Every number here comes from the weights file."""
import json
import logging
import sys

import numpy as np

from trace_common import ROOT, fired, layers, probabilities, save

GAME = ROOT / "games" / "breakout"
sys.path.insert(0, str(GAME))

logging.disable(logging.WARNING)

import policy  # noqa: E402
from lab import network  # noqa: E402
from minatar import Environment  # noqa: E402

weights = policy.load(GAME / "weights" / "attempt_4.npz")
W1, W2, W3 = weights["W1"], weights["W2"], weights["W3"]
PADDLE, BALL, TRAIL, BRICK = 0, 1, 2, 3
NOOP, LEFT, RIGHT = 0, 1, 3
ACTION_NAME = {NOOP: "stay", LEFT: "left", RIGHT: "right"}

LAYER1 = {
    0: "Paddle is left of the catch window (ball moving right and down)",
    1: "Paddle is not right of the catch window (ball moving right and down)",
    2: "Paddle is left of the catch window (ball moving right and up)",
    3: "Paddle is not right of the catch window (ball moving right and up)",
    4: "Paddle is left of the catch window (ball moving left and down)",
    5: "Paddle is not right of the catch window (ball moving left and down)",
    6: "Paddle is left of the catch window (ball moving left and up)",
    7: "Paddle is not right of the catch window (ball moving left and up)",
    8: "Ball is moving right",
    9: "Ball is moving down",
    10: "Ball is on row 8",
    11: "After a paddle bounce, the ball is heading right",
    12: "Ball is in a column right of the paddle",
    13: "Ball is in the paddle's column, or right of it",
    14: "Ball on row 8, columns 2 to 5",
    15: "Ball on row 8, columns 4 to 7",
}
LAYER2 = {
    0: "Move right: going right and down, paddle left of window",
    1: "Move left: going right and down, paddle right of window",
    2: "Move right: just bounced right, paddle left of window",
    3: "Move left: just bounced right, paddle right of window",
    4: "Move right: going right and up, paddle left of window",
    5: "Move left: going right and up, paddle right of window",
    6: "Move right: going left and down, paddle left of window",
    7: "Move left: going left and down, paddle right of window",
    8: "Move right: just bounced left, paddle left of window",
    9: "Move left: just bounced left, paddle right of window",
    10: "Move right: going left and up, paddle left of window",
    11: "Move left: going left and up, paddle right of window",
    12: "Tie: going right, under the ball, free column",
    13: "Tie: going left, under the ball, free column",
}
# The names must agree with the weights.
assert sorted(fired(np.abs(W1).sum(1))) == sorted(LAYER1)
assert sorted(fired(np.abs(W2).sum(1))) == sorted(LAYER2)
for unit, name in LAYER2.items():
    side = RIGHT if "right:" in name.lower() or (name.startswith("Tie") and "right" in name) else LEFT
    assert W3[side, unit] == 10.0, (unit, name)


def cells(state, channel):
    return [[int(r), int(c)] for r, c in np.argwhere(state[:, :, channel])]


def trace(env):
    state = env.state()
    x = policy.encode(state)
    out = layers(weights, x)
    probs = probabilities(out["logits"])
    return {
        "paddle": cells(state, PADDLE)[0][1],
        "ball": cells(state, BALL)[0],
        "trail": cells(state, TRAIL)[0],
        "bricks": cells(state, BRICK),
        "fired1": [{"unit": u, "name": LAYER1[u]} for u in fired(out["h1"]) if u in LAYER1],
        "fired2": [{"unit": u, "name": LAYER2[u]} for u in fired(out["h2"]) if u in LAYER2],
        "logits": {ACTION_NAME[a]: float(out["logits"][a]) for a in (NOOP, LEFT, RIGHT)},
        "probabilities": {ACTION_NAME[a]: float(probs[a]) for a in (NOOP, LEFT, RIGHT)},
    }


def play(seed):
    env = Environment("breakout", sticky_action_prob=0.1)
    env.seed(seed)
    env.reset()
    rng = np.random.default_rng([seed, 1])
    rows, step, done = [], 0, False
    while not done and step < 400:
        row = trace(env)
        row["step"] = step
        rows.append(row)
        action = network.sample_action(weights, policy.encode(env.state()), rng)
        _, done = env.act(action)
        step += 1
    return rows


def table(unit):
    """The unit's lookup on the ball's cell, as column numbers."""
    return (W1[unit, BALL::4].reshape(10, 10) / 10.0).tolist()


def main():
    replay = json.loads((GAME / "replay" / "replays.json").read_text())["attempt4"]
    rows = play(replay["seed"])

    def moving(r, side):
        p = r["probabilities"]
        return p[side] > 0.99

    def units(r):
        return {u["unit"] for u in r["fired1"]}

    going_down = lambda r: 9 in units(r) and r["ball"][0] < 7  # noqa: E731
    chase = next(r for r in rows if r["step"] > 10 and going_down(r) and (moving(r, "left") or moving(r, "right")))
    wait = next(r for r in rows if r["step"] > 10 and going_down(r) and r["step"] != chase["step"] and moving(r, "stay"))
    tie = next(r for r in rows if r["step"] > 10 and abs(max(r["probabilities"].values()) - 0.5) < 0.01)
    rising = next(r for r in rows if r["step"] > 10 and 9 not in units(r) and 10 not in units(r) and (moving(r, "left") or moving(r, "right")))

    save(
        "breakout",
        {
            "seed": replay["seed"],
            "positions": [
                {"title": "The ball is falling and the paddle must move", **chase},
                {"title": "The paddle is already in place", **wait},
                {"title": "At contact, two safe moves tie", **tie},
                {"title": "The ball is rising, so the paddle moves early", **rising},
            ],
            "tables": {
                "right_down": {"low": table(0), "high": table(1)},
                "right_up": {"low": table(2), "high": table(3)},
                "left_down": {"low": table(4), "high": table(5)},
                "left_up": {"low": table(6), "high": table(7)},
            },
            "direction": {
                "ball": [W1[8, (10 * 4 + x) * 4 + BALL] for x in range(10)],
                "trail": [W1[8, (10 * 4 + x) * 4 + TRAIL] for x in range(10)],
            },
            "down_ball": [W1[9, (y * 10 + 3) * 4 + BALL] for y in range(10)],
            "brick_weights": int(np.count_nonzero(W1[:, BRICK::4])),
            "used1": len(LAYER1),
            "used2": len(LAYER2),
            "total": int(sum(weights[k].size for k in weights)),
            "nonzero": int(sum(np.count_nonzero(weights[k]) for k in weights)),
        },
    )
    for name, p in (("chase", chase), ("wait", wait), ("tie", tie), ("rising", rising)):
        print(name, "step", p["step"], "ball", p["ball"], "trail", p["trail"], "paddle", p["paddle"], {k: round(v, 3) for k, v in p["probabilities"].items()}, [u["unit"] for u in p["fired2"]])


if __name__ == "__main__":
    main()
