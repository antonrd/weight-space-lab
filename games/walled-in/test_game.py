"""Rule tests for Walled In, using scripted moves and fixed boards. Nothing here tests strategy."""
import numpy as np

from lab import network

import game
import opponents
from game import DOWN, LEFT, RIGHT, UP, Game


def fresh(me=(4, 2), them=(5, 7)):
    g = Game(0, opponents.wanderer)
    g.my_walls[:] = False
    g.their_walls[:] = False
    g.me, g.them = me, them
    g.my_walls[me] = True
    g.their_walls[them] = True
    return g


def test_starts_are_mirrored_and_in_range():
    for seed in range(300):
        g = Game(seed, opponents.wanderer)
        assert 1 <= g.me[0] <= 8 and 1 <= g.me[1] <= 3
        assert g.them == (9 - g.me[0], 9 - g.me[1])
        assert g.my_walls.sum() == 1 and g.their_walls.sum() == 1


def test_moves_leave_walls():
    g = fresh()
    assert g.resolve(RIGHT, LEFT) is None
    assert g.me == (4, 3) and g.them == (5, 6)
    assert g.my_walls[4, 2] and g.my_walls[4, 3] and g.their_walls[5, 7] and g.their_walls[5, 6]


def test_action_directions():
    for action, cell in ((UP, (3, 2)), (DOWN, (5, 2)), (LEFT, (4, 1)), (RIGHT, (4, 3))):
        g = fresh()
        g.resolve(action, UP)
        assert g.me == cell


def test_leaving_the_board_loses():
    assert fresh(me=(0, 2)).resolve(UP, LEFT) == 0.0
    assert fresh(me=(4, 0)).resolve(LEFT, LEFT) == 0.0


def test_wall_crash_loses_and_opponent_crash_wins():
    g = fresh()
    g.their_walls[4, 3] = True
    assert g.resolve(RIGHT, LEFT) == 0.0
    g = fresh()
    g.my_walls[5, 6] = True
    assert g.resolve(RIGHT, LEFT) == 1.0


def test_both_crash_is_a_draw():
    assert fresh(me=(0, 2), them=(0, 7)).resolve(UP, UP) == 0.5


def test_same_cell_is_a_draw():
    assert fresh(me=(4, 3), them=(4, 5)).resolve(RIGHT, LEFT) == 0.5


def test_moving_into_a_current_head_crashes():
    assert fresh(me=(4, 3), them=(4, 4)).resolve(RIGHT, LEFT) == 0.5
    assert fresh(me=(4, 3), them=(4, 4)).resolve(RIGHT, RIGHT) == 0.0


def test_result_stays_after_the_end():
    g = fresh(me=(0, 2))
    assert g.resolve(UP, LEFT) == 0.0
    assert g.step(DOWN) == 0.0


def test_state_encoding():
    g = fresh()
    g.resolve(RIGHT, LEFT)
    x = g.state()
    assert x.shape == (400,)
    assert x[(4 * 10 + 3) * 4 + game.ME] == 1 and x[game.ME::4].sum() == 1
    assert x[(5 * 10 + 6) * 4 + game.OPPONENT] == 1 and x[game.OPPONENT::4].sum() == 1
    assert x[(4 * 10 + 2) * 4 + game.MY_WALLS] == 1 and x[game.MY_WALLS::4].sum() == 2
    assert x[(5 * 10 + 7) * 4 + game.THEIR_WALLS] == 1 and x[game.THEIR_WALLS::4].sum() == 2


def test_distances():
    occupied = np.zeros((10, 10), dtype=bool)
    occupied[:, 5] = True
    seen = opponents.distances(occupied, (0, 0))
    assert seen[0][0] == 0 and seen[0][4] == 4 and seen[9][0] == 9 and seen[0][6] == -1


def test_opponents_take_a_safe_move_when_one_exists():
    rng = np.random.default_rng(0)
    for name, opponent in opponents.OPPONENTS.items():
        for seed in range(60):
            setup = np.random.default_rng(seed)
            occupied = setup.random((10, 10)) < 0.35
            head, enemy = (4, 4), (7, 2)
            occupied[head] = occupied[enemy] = True
            if opponents.safe_actions(occupied, head):
                action = opponent(occupied.copy(), head, enemy, rng)
                assert action in opponents.safe_actions(occupied, head), name


def test_space_seeker_prefers_the_bigger_region():
    occupied = np.zeros((10, 10), dtype=bool)
    occupied[:, 1] = True
    occupied[5, 1] = False
    occupied[5, 0] = occupied[5, 2] = False
    head = (5, 1)
    assert opponents.space_seeker(occupied, head, (0, 9), np.random.default_rng(0)) == RIGHT


def test_same_seed_same_game():
    def play(seed):
        g = Game(seed, opponents.territory_player)
        moves = np.random.default_rng(seed + 1)
        history = [g.state().copy()]
        while g.result is None:
            g.step(int(moves.integers(4)))
            history.append(g.state().copy())
        return np.array(history)

    assert (play(7) == play(7)).all()


def test_weight_count():
    assert network.weight_count(game.INPUTS, game.ACTIONS) == 14_020


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
