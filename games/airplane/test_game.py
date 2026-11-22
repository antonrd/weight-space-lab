"""Rule tests for Airplane, using scripted moves and fixed boards. Nothing here tests strategy."""
import numpy as np

from lab import network

import game
from game import Game


def quiet(seed=0):
    """A game with no sticky repeats, so scripted moves are exact."""
    return Game(seed, sticky=0.0)


def clear(g):
    g.red[:] = False
    g.green[:] = False


def test_starts_empty_in_column_4():
    g = quiet()
    assert g.plane == 4 and not g.red.any() and not g.green.any() and not g.done


def test_moves_and_clamps():
    g = quiet()
    g.step(game.LEFT)
    assert g.plane == 3
    g.step(game.RIGHT)
    g.step(game.RIGHT)
    assert g.plane == 5
    g.plane = 0
    clear(g)
    g.step(game.LEFT)
    assert g.plane == 0
    g.plane = 9
    clear(g)
    g.step(game.RIGHT)
    assert g.plane == 9


def test_objects_fall_one_row():
    g = quiet()
    clear(g)
    g.red[3, 2] = True
    g.green[5, 7] = True
    g.step(game.STAY)
    assert g.red[4, 2] and not g.red[3, 2]
    assert g.green[6, 7] and not g.green[5, 7]


def test_plane_moves_before_objects_fall():
    g = quiet()
    clear(g)
    g.red[8, 4] = True
    _, done = g.step(game.LEFT)
    assert not done, "moving out of the way on the last step must be safe"
    g = quiet()
    clear(g)
    g.red[8, 3] = True
    _, done = g.step(game.LEFT)
    assert done, "moving under a falling red must end the game"


def test_red_ends_game_and_green_scores():
    g = quiet()
    clear(g)
    g.red[8, 4] = True
    reward, done = g.step(game.STAY)
    assert reward == 0 and done
    assert g.step(game.STAY) == (0, True)
    g = quiet()
    clear(g)
    g.green[8, 4] = True
    reward, done = g.step(game.STAY)
    assert reward == 1 and not done


def test_row_9_is_cleared_after_each_step():
    g = quiet()
    clear(g)
    g.red[8, 7] = True
    g.green[8, 1] = True
    reward, done = g.step(game.STAY)
    assert reward == 0 and not done
    assert not g.red[9].any() and not g.green[9].any()


def test_path_rule_function():
    def row(*columns):
        r = np.zeros(10, dtype=bool)
        r[list(columns)] = True
        return r

    assert game.path_rule_holds(row())
    assert game.path_rule_holds(row(0, 2, 4))
    assert game.path_rule_holds(row(3, 4, 7))
    assert not game.path_rule_holds(row(3, 4, 5))
    assert not game.path_rule_holds(row(0, 1))
    assert not game.path_rule_holds(row(8, 9))


def test_spawned_rows_obey_all_limits():
    g = quiet(seed=1)
    counts = np.zeros(4)
    greens = 0
    rows = 20_000
    for _ in range(rows):
        clear(g)
        g._spawn()
        red, green = g.red[0], g.green[0]
        assert game.path_rule_holds(red)
        for c in range(10):
            assert not red[max(0, c - 1) : c + 2].all(), "column has no free cell below"
        assert red.sum() <= 3 and green.sum() <= 1
        assert not (red & green).any()
        counts[red.sum()] += 1
        greens += green.sum()
    assert np.allclose(counts / rows, game.RED_COUNT_PROBS, atol=0.015), counts / rows
    assert abs(greens / rows - game.GREEN_PROB) < 0.015


def test_sticky_repeats_previous_action():
    g = Game(0, sticky=1.0)
    g.last_action = game.RIGHT
    g.step(game.LEFT)
    assert g.plane == 5


def test_sticky_rate():
    g = Game(3)
    clear(g)
    repeats, n = 0, 5000
    for i in range(n):
        g.done = False
        g.last_action = game.STAY
        clear(g)
        g.step(game.RIGHT)
        repeats += g.last_action == game.STAY
    assert abs(repeats / n - game.STICKY) < 0.02


def test_state_encoding():
    g = quiet()
    clear(g)
    g.red[2, 3] = True
    g.green[5, 6] = True
    x = g.state()
    assert x.shape == (300,) and x.sum() == 3
    assert x[(9 * 10 + 4) * 3 + game.PLANE] == 1
    assert x[(2 * 10 + 3) * 3 + game.RED] == 1
    assert x[(5 * 10 + 6) * 3 + game.GREEN] == 1


def test_same_seed_same_game():
    def play(seed):
        g = Game(seed)
        moves = np.random.default_rng(99)
        history = []
        for _ in range(300):
            g.step(int(moves.integers(3)))
            history.append(g.state().copy())
            g.done = False
        return np.array(history)

    assert (play(5) == play(5)).all()
    assert not (play(5) == play(6)).all()


def test_weight_count():
    assert network.weight_count(game.INPUTS, game.ACTIONS) == 10_787


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
