"""Walled In: two players move at once on a 10 x 10 board, each leaving a permanent wall. Last one moving wins.

Each step both players choose a direction at the same time, then both move. A player crashes by leaving the board
or entering a cell that already has a wall, which includes both players' current cells. If both enter the same
empty cell, both crash. If both crash on the same step the game is a draw. There's no staying still and no random
repeats.

Starts are point-symmetric: the network starts in column 1 to 3 and row 1 to 8, the opponent at the mirror cell.

Result for the network: 1 for a win, 0.5 for a draw, 0 for a loss.
State: 10 x 10 x 4 flattened, index = (row * 10 + column) * 4 + channel.
Channels: my head, opponent's head, my walls, opponent's walls. Each wall channel includes that player's head.
Actions: 0 up, 1 down, 2 left, 3 right.
"""
import numpy as np

SIZE = 10
ME, OPPONENT, MY_WALLS, THEIR_WALLS = 0, 1, 2, 3
CHANNELS = 4
INPUTS = SIZE * SIZE * CHANNELS
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTIONS = 4
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
STEP_CAP = 100  # Unreachable: the board fills first. It only labels results consistently with the other games.


def on_board(cell):
    return 0 <= cell[0] < SIZE and 0 <= cell[1] < SIZE


def moved(cell, action):
    return cell[0] + MOVES[action][0], cell[1] + MOVES[action][1]


class Game:
    def __init__(self, seed, opponent):
        self.rng = np.random.default_rng([seed, 0])
        self.opponent = opponent
        row, column = int(self.rng.integers(1, 9)), int(self.rng.integers(1, 4))
        self.me = (row, column)
        self.them = (SIZE - 1 - row, SIZE - 1 - column)
        self.my_walls = np.zeros((SIZE, SIZE), dtype=bool)
        self.their_walls = np.zeros((SIZE, SIZE), dtype=bool)
        self.my_walls[self.me] = True
        self.their_walls[self.them] = True
        self.result = None

    def occupied(self):
        return self.my_walls | self.their_walls

    def state(self):
        x = np.zeros(INPUTS)
        x[(self.me[0] * SIZE + self.me[1]) * CHANNELS + ME] = 1
        x[(self.them[0] * SIZE + self.them[1]) * CHANNELS + OPPONENT] = 1
        x[MY_WALLS::CHANNELS] = self.my_walls.reshape(-1)
        x[THEIR_WALLS::CHANNELS] = self.their_walls.reshape(-1)
        return x

    def step(self, action):
        """Returns the result for the network, or None while the game continues."""
        if self.result is not None:
            return self.result
        their_action = self.opponent(self.occupied(), self.them, self.me, self.rng)
        return self.resolve(action, their_action)

    def resolve(self, action, their_action):
        occupied = self.occupied()
        mine, theirs = moved(self.me, action), moved(self.them, their_action)
        i_crash = not on_board(mine) or occupied[mine]
        they_crash = not on_board(theirs) or occupied[theirs]
        if mine == theirs:
            i_crash = they_crash = True
        if i_crash or they_crash:
            self.result = 0.5 if i_crash and they_crash else (0.0 if i_crash else 1.0)
            return self.result
        self.me, self.them = mine, theirs
        self.my_walls[mine] = True
        self.their_walls[theirs] = True
        return None
