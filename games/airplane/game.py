"""Airplane: a plane on the bottom row dodges falling red objects and collects falling green ones.

Each step, in order:
1. With probability STICKY the previous action repeats. The plane moves, clamped at the edges.
2. All objects move down one row.
3. A red object reaching row 9 in the plane's column ends the game. A green one there scores +1.
4. Anything on row 9 is removed.
5. New objects spawn on row 0.

Path rule for each spawned row: no three adjacent reds, and no two reds in columns 0-1 or in columns 8-9. So
from any column, the cell straight below or one of those diagonally below is free, and the plane can never be
boxed in. A sticky repeat can still move the plane into a red.

State: 10 x 10 x 3 flattened, index = (row * 10 + column) * 3 + channel. Channels: plane, red, green.
Actions: 0 stay, 1 left, 2 right.
"""
import numpy as np

SIZE = 10
PLANE_ROW = SIZE - 1
START_COLUMN = 4
PLANE, RED, GREEN = 0, 1, 2
CHANNELS = 3
INPUTS = SIZE * SIZE * CHANNELS
STAY, LEFT, RIGHT = 0, 1, 2
ACTIONS = 3

STICKY = 0.1
STEP_CAP = 10_000
RED_COUNT_PROBS = (0.35, 0.35, 0.2, 0.1)
GREEN_PROB = 0.35


def path_rule_holds(red_row):
    """True if every column has a free cell straight below or diagonally below it."""
    return all(not red_row[max(0, c - 1) : c + 2].all() for c in range(SIZE))


class Game:
    def __init__(self, seed, sticky=STICKY):
        self.rng = np.random.default_rng([seed, 0])
        self.sticky = sticky
        self.plane = START_COLUMN
        self.red = np.zeros((SIZE, SIZE), dtype=bool)
        self.green = np.zeros((SIZE, SIZE), dtype=bool)
        self.last_action = STAY
        self.done = False

    def _spawn(self):
        count = self.rng.choice(len(RED_COUNT_PROBS), p=RED_COUNT_PROBS)
        while True:
            row = np.zeros(SIZE, dtype=bool)
            row[self.rng.choice(SIZE, size=count, replace=False)] = True
            if path_rule_holds(row):
                break
        self.red[0] = row
        if self.rng.random() < GREEN_PROB:
            self.green[0, self.rng.choice(np.flatnonzero(~row))] = True

    def step(self, action):
        """Returns (reward, done)."""
        if self.done:
            return 0, True
        if self.rng.random() < self.sticky:
            action = self.last_action
        self.last_action = action
        if action == LEFT:
            self.plane = max(0, self.plane - 1)
        elif action == RIGHT:
            self.plane = min(SIZE - 1, self.plane + 1)

        self.red[1:] = self.red[:-1].copy()
        self.green[1:] = self.green[:-1].copy()
        self.red[0] = False
        self.green[0] = False

        reward = int(self.green[PLANE_ROW, self.plane])
        self.done = bool(self.red[PLANE_ROW, self.plane])
        self.red[PLANE_ROW] = False
        self.green[PLANE_ROW] = False
        self._spawn()
        return reward, self.done

    def state(self):
        x = np.zeros(INPUTS)
        x[(PLANE_ROW * SIZE + self.plane) * CHANNELS + PLANE] = 1
        x[RED::CHANNELS] = self.red.reshape(-1)
        x[GREEN::CHANNELS] = self.green.reshape(-1)
        return x
