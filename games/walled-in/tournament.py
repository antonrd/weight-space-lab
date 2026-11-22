"""Round-robin tournament: Walled In networks and the lookahead program play each other. Run from this directory.

The game treats the two seats differently only by where they start, and those starts are mirror images. Networks expect to
start on the left, so the second seat sees the board rotated by 180 degrees with its own and the opponent's channels
swapped, and its move is rotated back. After that, both seats see the same kind of position. Each pair plays the same seeds
from both seats. A draw counts as half. Seeds are separate from the scored and diagnostic ones.

Because the networks are nearly deterministic and there are only 24 starts, many games can repeat, so distinct games are
counted too.
"""
import argparse
import json
import os
import sys
from functools import partial
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "flood")]

import numpy as np  # noqa: E402

from lab import network, scoring  # noqa: E402

import flood_network as fn  # noqa: E402
import flood_program  # noqa: E402
import game  # noqa: E402
import opponents  # noqa: E402

FIRST_SEED = 8_000_000
# Name: (kind, weights path). The fixed list is the tournament's field, in the order reported.
PLAYERS = {
    "flood_1": ("flood", "flood/weights/attempt_1.npz"),
    "flood_2": ("flood", "flood/weights/attempt_2.npz"),
    "flood_ppo": ("flood", "flood/weights/ppo_seed1.npz"),
    "flood_2_tuned": ("flood", "flood/weights/finetune_attempt_2.npz"),
    "small_2": ("small", "weights/attempt_2.npz"),
    "small_ppo": ("small", "weights/ppo_seed1.npz"),
    "lookahead": ("program", None),
}
# Extra players, as "name=kind:path;..." with paths relative to this directory. Workers inherit the environment.
for _spec in os.environ.get("TOURNAMENT_EXTRA", "").split(";"):
    if _spec.strip():
        _name, _rest = _spec.split("=", 1)
        _kind, _path = _rest.split(":", 1)
        PLAYERS[_name.strip()] = (_kind.strip(), _path.strip())
ROTATED_ACTION = [game.DOWN, game.UP, game.RIGHT, game.LEFT]
_loaded = {}


def load_player(name):
    if name not in _loaded:
        kind, path = PLAYERS[name]
        weights = None
        if kind == "flood":
            weights = fn.load(path)
        elif kind == "small":
            weights = network.load(path, game.INPUTS, game.ACTIONS)
        _loaded[name] = (kind, weights)
    return _loaded[name]


def view(state, seat):
    """The flat state as this seat should see it. Seat 0 is the game's own view."""
    if seat == 0:
        return state
    grid = state.reshape(game.SIZE, game.SIZE, game.CHANNELS)[::-1, ::-1]
    return grid[:, :, [game.OPPONENT, game.ME, game.THEIR_WALLS, game.MY_WALLS]].reshape(-1)


def choose(name, x, rng):
    kind, weights = load_player(name)
    if kind == "flood":
        return fn.sample_action(weights, x, rng)
    if kind == "small":
        return network.sample_action(weights, x, rng)
    if kind == "flood_program":
        return flood_program.sample_action(x, rng)
    if kind == "flood_program_uncapped":
        return flood_program.sample_action(x, rng, steps=None)
    grid = x.reshape(game.SIZE, game.SIZE, game.CHANNELS)
    occupied = (grid[:, :, game.MY_WALLS] + grid[:, :, game.THEIR_WALLS]) > 0
    me = tuple(int(v) for v in np.argwhere(grid[:, :, game.ME])[0])
    them = tuple(int(v) for v in np.argwhere(grid[:, :, game.OPPONENT])[0])
    return opponents.territory_player(occupied, me, them, rng)


def play(first, second, seed):
    """Returns the result for the first seat, the number of moves, and the moves themselves."""
    g = game.Game(seed, None)
    rngs = [np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])]
    moves = [g.me]
    result = None
    while result is None:
        state = g.state()
        action = choose(first, view(state, 0), rngs[0])
        other = ROTATED_ACTION[choose(second, view(state, 1), rngs[1])]
        moves.append((action, other))
        result = g.resolve(action, other)
    return result, len(moves) - 1, str(moves)


def worker(first, second, args):
    _, seed = args
    return play(first, second, seed)


def match(a, b, games_per_seat, seed):
    """a's score from each seat, with wins, draws, losses and distinct games."""
    rows_a_first = scoring.score_episodes(partial(worker, a, b), None, games_per_seat, seed)
    rows_a_second = scoring.score_episodes(partial(worker, b, a), None, games_per_seat, seed)
    results = [r[0] for r in rows_a_first] + [1 - r[0] for r in rows_a_second]
    return {
        "a": a,
        "b": b,
        "score_a": float(np.mean(results)),
        "score_a_first_seat": float(np.mean([r[0] for r in rows_a_first])),
        "score_a_second_seat": float(np.mean([1 - r[0] for r in rows_a_second])),
        "a_wins": results.count(1.0),
        "draws": results.count(0.5),
        "b_wins": results.count(0.0),
        "games": len(results),
        "distinct_games": len({r[2] for r in rows_a_first}) + len({r[2] for r in rows_a_second}),
        "mean_moves": float(np.mean([r[1] for r in rows_a_first + rows_a_second])),
    }


def check_view():
    """Rotating twice is the identity, and a game's two seats start from the same-looking position."""
    g = game.Game(FIRST_SEED, None)
    state = g.state()
    assert np.array_equal(view(view(state, 1), 1), state)
    assert np.array_equal(view(state, 1), state), "the seats should look identical at the start"
    assert [ROTATED_ACTION[ROTATED_ACTION[a]] for a in range(4)] == [0, 1, 2, 3]
    assert game.MOVES[ROTATED_ACTION[game.UP]] == (1, 0) and game.MOVES[ROTATED_ACTION[game.LEFT]] == (0, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--players", nargs="+", default=list(PLAYERS))
    parser.add_argument("--games-per-seat", type=int, default=500)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--self-play", action="store_true", help="also play each player against itself, as a check")
    parser.add_argument("--save", default=None)
    args = parser.parse_args()
    check_view()
    pairs = list(combinations(args.players, 2))
    if args.self_play:
        pairs = [(p, p) for p in args.players] + pairs
    matches = []
    for a, b in pairs:
        result = match(a, b, args.games_per_seat, args.seed)
        matches.append(result)
        print(
            f"{a} vs {b}: {result['score_a'] * 100:.1f}% (seats {result['score_a_first_seat'] * 100:.1f}% / "
            f"{result['score_a_second_seat'] * 100:.1f}%), {result['a_wins']} / {result['draws']} / {result['b_wins']}, "
            f"{result['distinct_games']} distinct of {result['games']}, {result['mean_moves']:.1f} moves",
            flush=True,
        )
    if args.save:
        Path(args.save).write_text(
            json.dumps({"seed": args.seed, "games_per_seat": args.games_per_seat, "matches": matches}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
