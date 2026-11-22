"""A tanh network with two hidden layers, independent of how its weights were produced."""
import numpy as np


def shapes(inputs, actions, hidden=32):
    return {
        "W1": (hidden, inputs),
        "b1": (hidden,),
        "W2": (hidden, hidden),
        "b2": (hidden,),
        "W3": (actions, hidden),
        "b3": (actions,),
    }


def weight_count(inputs, actions, hidden=32):
    return sum(int(np.prod(shape)) for shape in shapes(inputs, actions, hidden).values())


def check_shapes(weights, inputs, actions, hidden=32):
    for name, shape in shapes(inputs, actions, hidden).items():
        if weights[name].shape != shape:
            raise ValueError(f"{name}: expected {shape}, got {weights[name].shape}")


def load(path, inputs, actions, hidden=32):
    with np.load(path, allow_pickle=False) as data:
        weights = {name: data[name].astype(np.float64) for name in shapes(inputs, actions, hidden)}
    check_shapes(weights, inputs, actions, hidden)
    return weights


def zero_weights(inputs, actions, hidden=32):
    return {name: np.zeros(shape) for name, shape in shapes(inputs, actions, hidden).items()}


def logits(weights, x):
    h1 = np.tanh(weights["W1"] @ x + weights["b1"])
    h2 = np.tanh(weights["W2"] @ h1 + weights["b2"])
    return weights["W3"] @ h2 + weights["b3"]


def sample_action(weights, x, rng):
    z = logits(weights, x)
    z = z - z.max()
    p = np.exp(z)
    return int(np.searchsorted(np.cumsum(p), rng.random() * p.sum()))
