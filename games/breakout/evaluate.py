"""Score a weights file on MinAtar Breakout and save the result as JSON.

Conditions: actions sampled from the logits, sticky actions 0.1, 10,000-step cap.
"""
import logging

import numpy as np

from lab import scoring

import policy

logging.disable(logging.WARNING)
from minatar import Environment  # noqa: E402

STEP_CAP = 10_000
STICKY = 0.1


def run_episode(weights, seed):
    env = Environment("breakout", sticky_action_prob=STICKY)
    env.seed(seed)
    env.reset()
    rng = np.random.default_rng([seed, 1])
    score, steps, done = 0, 0, False
    while not done and steps < STEP_CAP:
        action = policy.sample_action(weights, policy.encode(env.state()), rng)
        reward, done = env.act(action)
        score += reward
        steps += 1
    return score, steps, bool(done)


def _worker(args):
    path, seed = args
    return run_episode(policy.load(path), seed)


if __name__ == "__main__":
    scoring.main(_worker, sticky=STICKY, step_cap=STEP_CAP)
