"""Compare flood-fill attempt 2 with its program twin (flood_program.py). Run from this directory.

1. Agreement: positions from the network's own games against each opponent, on seeds 7,000,000 onward, which no other
   script uses. On each position, the network and the program each give 4 logits. Reported: positions where the best
   moves differ, the largest gap between their move probabilities, and how often they'd pick a different move from
   the same random draw.
2. Scores: the program on the same 1,000 scored games per opponent as the network, compared game by game. With the
   same seeds and the same random draws, identical decisions give identical games.

Both checks are also run for the uncapped program, which spreads until nothing changes instead of 30 steps.
Head-to-head games use tournament.py.
"""
import json
import sys
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent.parent.parent)]

import numpy as np  # noqa: E402

from lab import scoring  # noqa: E402

import flood_network as fn  # noqa: E402
import flood_program as fp  # noqa: E402
import game  # noqa: E402
import opponents  # noqa: E402

WEIGHTS = str(HERE / "weights/attempt_2.npz")
AGREEMENT_SEED = 7_000_000
AGREEMENT_GAMES = 300
DRAWS = 20
TIE = 1e-3  # logits within this of the maximum count as best. One cell is worth 20.
_weights = None


def weights():
    global _weights
    if _weights is None:
        _weights = fn.load(WEIGHTS)
    return _weights


def choose(player, x, rng):
    if player == "network":
        return fn.sample_action(weights(), x, rng)
    return fp.sample_action(x, rng, steps=fp.STEPS if player == "program" else None)


def play(player, opponent_name, seed, record=False):
    g = game.Game(seed, opponents.OPPONENTS[opponent_name])
    rng = np.random.default_rng([seed, 1])
    states, path, result = [], [g.me, g.them], None
    while result is None:
        x = g.state()
        if record:
            states.append(x)
        result = g.step(choose(player, x, rng))
        path += [g.me, g.them]
    return result, str(path), states


def positions_worker(opponent_name, args):
    _, seed = args
    return play("network", opponent_name, seed, record=True)[2]


def score_worker(player, opponent_name, args):
    _, seed = args
    result, path, _ = play(player, opponent_name, seed)
    return result, path


def best(z):
    return set(np.flatnonzero(z >= z.max() - TIE).tolist())


def probabilities(z):
    p = np.exp(z - z.max())
    return p / p.sum()


def pick(z, u):
    p = np.exp(z - z.max())
    return int(np.searchsorted(np.cumsum(p), u * p.sum()))


def agreement(states, steps):
    w = weights()
    rng = np.random.default_rng(0)
    best_differs, prob_gaps, pick_differs, examples = 0, [], 0, []
    for x in states:
        zn, zp = fn.logits(w, x), fp.logits(x, steps)
        if best(zn) != best(zp):
            best_differs += 1
            if len(examples) < 5:
                examples.append({"network": np.round(zn, 3).tolist(), "program": zp.tolist()})
        prob_gaps.append(float(np.abs(probabilities(zn) - probabilities(zp)).max()))
        draws = rng.random(DRAWS)
        pick_differs += sum(pick(zn, u) != pick(zp, u) for u in draws)
    return {
        "positions": len(states),
        "best_moves_differ": best_differs,
        "largest_probability_gap": max(prob_gaps),
        "positions_with_probability_gap_over_0.01": int(sum(g > 0.01 for g in prob_gaps)),
        "picks_differ": int(pick_differs),
        "picks_compared": len(states) * DRAWS,
        "examples": examples,
    }


def main():
    states = []
    for name in opponents.OPPONENTS:
        for game_states in scoring.score_episodes(partial(positions_worker, name), None, AGREEMENT_GAMES, AGREEMENT_SEED):
            states.extend(game_states)
    out = {"agreement": {}, "scores": {}}
    for label, steps in (("program", fp.STEPS), ("program_uncapped", None)):
        out["agreement"][label] = agreement(states, steps)
        print(label, "agreement:", json.dumps({k: v for k, v in out["agreement"][label].items() if k != "examples"}), flush=True)

    per_game = {}
    for player in ("network", "program", "program_uncapped"):
        per_game[player] = {}
        for name in opponents.OPPONENTS:
            rows = scoring.score_episodes(partial(score_worker, player, name), None, 1000, scoring.DEFAULT_SEED)
            per_game[player][name] = rows
    for player in ("network", "program", "program_uncapped"):
        summary = {}
        for name in opponents.OPPONENTS:
            rows = per_game[player][name]
            scores = [r[0] for r in rows]
            same = sum(a == b for a, b in zip(rows, per_game["network"][name]))
            summary[name] = {
                "score": float(np.mean(scores)),
                "wins": scores.count(1.0),
                "draws": scores.count(0.5),
                "losses": scores.count(0.0),
                "games_identical_to_network": int(same),
            }
        summary["overall"] = float(np.mean([summary[n]["score"] for n in opponents.OPPONENTS]))
        out["scores"][player] = summary
        print(player, "overall", round(summary["overall"] * 100, 1), {n: (round(summary[n]["score"] * 100, 1), summary[n]["games_identical_to_network"]) for n in opponents.OPPONENTS}, flush=True)

    Path(HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/twin.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
