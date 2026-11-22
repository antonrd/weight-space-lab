"""Breakout's 400 -> 32 -> 32 -> 6 network, using the shared implementation in lab.network."""
import numpy as np

from lab import network

INPUTS, ACTIONS = 400, 6
ARRAYS = network.shapes(INPUTS, ACTIONS)
N_WEIGHTS = network.weight_count(INPUTS, ACTIONS)

logits = network.logits
sample_action = network.sample_action


def encode(state):
    """Flatten a MinAtar (10, 10, 4) bool state. Index = (y * 10 + x) * 4 + channel."""
    return state.astype(np.float64).reshape(-1)


def load(path):
    return network.load(path, INPUTS, ACTIONS)


def check_shapes(weights):
    network.check_shapes(weights, INPUTS, ACTIONS)


def zero_weights():
    return network.zero_weights(INPUTS, ACTIONS)
