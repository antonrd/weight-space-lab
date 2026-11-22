"""Score a weights file on Airplane and save the result as JSON.

Conditions: actions sampled from the logits, sticky actions 0.1, 10,000-step cap.
"""
import numpy as np

from lab import network, scoring

import game


def load(path):
    return network.load(path, game.INPUTS, game.ACTIONS)


def run_episode(weights, seed):
    g = game.Game(seed)
    rng = np.random.default_rng([seed, 1])
    score, steps, done = 0, 0, False
    while not done and steps < game.STEP_CAP:
        action = network.sample_action(weights, g.state(), rng)
        reward, done = g.step(action)
        score += reward
        steps += 1
    return score, steps, done


def _worker(args):
    path, seed = args
    return run_episode(load(path), seed)


if __name__ == "__main__":
    scoring.main(_worker, sticky=game.STICKY, step_cap=game.STEP_CAP)
