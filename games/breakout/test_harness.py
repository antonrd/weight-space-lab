"""Checks the encoding layout and sampling. Uses no written weights."""
import logging

import numpy as np

import policy

logging.disable(logging.WARNING)
from minatar import Environment  # noqa: E402


def idx(y, x, channel):
    return (y * 10 + x) * 4 + channel


def test_encoding_layout():
    env = Environment("breakout", sticky_action_prob=0.0)
    env.seed(3)
    env.reset()
    for _ in range(3):
        env.act(0)
    inner = env.env
    x = policy.encode(env.state())
    assert x.shape == (400,)
    assert x[idx(9, inner.pos, 0)] == 1
    assert x[idx(inner.ball_y, inner.ball_x, 1)] == 1
    assert x[idx(inner.last_y, inner.last_x, 2)] == 1
    assert x[idx(1, 5, 3)] == inner.brick_map[1, 5]
    assert x[[idx(y, c, 0) for y in range(10) for c in range(10)]].sum() == 1
    assert x[[idx(y, c, 1) for y in range(10) for c in range(10)]].sum() == 1
    assert x[[idx(y, c, 2) for y in range(10) for c in range(10)]].sum() == 1


def test_weight_count():
    assert policy.N_WEIGHTS == 14_086


def test_zero_weights_sample_uniformly():
    rng = np.random.default_rng(0)
    w = policy.zero_weights()
    x = np.zeros(400)
    counts = np.bincount([policy.sample_action(w, x, rng) for _ in range(6000)], minlength=6)
    assert counts.min() > 850 and counts.max() < 1150, counts


def test_sampling_follows_logits():
    rng = np.random.default_rng(0)
    w = policy.zero_weights()
    w["b3"][3] = 50.0
    x = np.zeros(400)
    assert all(policy.sample_action(w, x, rng) == 3 for _ in range(200))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
