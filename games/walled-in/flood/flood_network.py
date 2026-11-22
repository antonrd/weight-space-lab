"""A small convolutional network with tied weights for Walled In, independent of how its weights were produced.

Every unit is tanh of a weighted sum over a 3x3 neighbourhood plus a bias, with the same weights at every board cell.
Input channels pad with 0 beyond the board, and hidden channels with -1, which means "off".

Layers, where "per move" means one map for each of the 4 actions, all using the same weights except `start`:
    free       from my walls and their walls
    start      from my head and free, with separate weights per move
    opp_start  from the opponent's head, free and start, per move
    head_on    from the opponent's head and start, per move
    spread     mine from (mine, opponent's, free), opponent's from (opponent's, mine, free), repeated `steps` times per move
    output     one logit per move: 5 shared weights on the summed start, head_on, first mine, last mine and last opponent's maps
"""
import numpy as np

SIZE = 10
ME, OPPONENT, MY_WALLS, THEIR_WALLS = 0, 1, 2, 3
INPUT_CHANNELS = 4
ACTIONS = 4
SHAPES = {
    "w_free": (2, 3, 3),
    "b_free": (),
    "w_start": (ACTIONS, 2, 3, 3),
    "b_start": (ACTIONS,),
    "w_opp_start": (3, 3, 3),
    "b_opp_start": (),
    "w_head_on": (2, 3, 3),
    "b_head_on": (),
    "w_mine": (3, 3, 3),
    "b_mine": (),
    "w_theirs": (3, 3, 3),
    "b_theirs": (),
    "w_output": (5,),
}


def weight_count():
    return sum(int(np.prod(shape)) for shape in SHAPES.values())


def load(path):
    with np.load(path, allow_pickle=False) as data:
        weights = {name: data[name].astype(np.float64) for name in SHAPES}
        weights["steps"] = int(data["steps"])
    for name, shape in SHAPES.items():
        if weights[name].shape != shape:
            raise ValueError(f"{name}: expected {shape}, got {weights[name].shape}")
    return weights


def pad(x, fill):
    """Add one cell beyond the board on each side of the last two axes."""
    out = np.full(x.shape[:-2] + (SIZE + 2, SIZE + 2), float(fill))
    out[..., 1 : SIZE + 1, 1 : SIZE + 1] = x
    return out


def conv(channels, kernel, bias):
    """tanh(sum of weight * neighbour + bias). kernel[channel, i, j] reads the cell at row offset i - 1, column offset j - 1."""
    total = np.asarray(bias, dtype=np.float64)
    for channel, i, j in zip(*np.nonzero(kernel)):
        total = total + kernel[channel, i, j] * channels[channel][..., i : SIZE + i, j : SIZE + j]
    return np.tanh(total)


def board(x):
    """Turn the flat state into input channels of shape (10, 10), padded with 0."""
    grid = np.moveaxis(x.reshape(SIZE, SIZE, INPUT_CHANNELS), -1, 0)
    return [pad(grid[channel], 0.0) for channel in range(INPUT_CHANNELS)]


def run(w, x):
    """All maps the network computes, as activations in the range -1 to 1."""
    inputs = board(x)
    free = pad(conv([inputs[MY_WALLS], inputs[THEIR_WALLS]], w["w_free"], w["b_free"]), -1.0)
    start = np.stack([conv([inputs[ME], free], w["w_start"][a], w["b_start"][a]) for a in range(ACTIONS)])
    start_padded = pad(start, -1.0)
    opp_start = conv([inputs[OPPONENT], free, start_padded], w["w_opp_start"], w["b_opp_start"])
    head_on = conv([inputs[OPPONENT], start_padded], w["w_head_on"], w["b_head_on"])

    mine, theirs = start_padded, pad(opp_start, -1.0)
    first_mine = None
    for step in range(w["steps"]):
        next_mine = conv([mine, theirs, free], w["w_mine"], w["b_mine"])
        next_theirs = conv([theirs, mine, free], w["w_theirs"], w["b_theirs"])
        mine, theirs = pad(next_mine, -1.0), pad(next_theirs, -1.0)
        if step == 0:
            first_mine = next_mine
    last_mine, last_theirs = mine[..., 1:-1, 1:-1], theirs[..., 1:-1, 1:-1]
    return {
        "free": free[1:-1, 1:-1],
        "start": start,
        "opp_start": opp_start,
        "head_on": head_on,
        "first_mine": first_mine,
        "last_mine": last_mine,
        "last_theirs": last_theirs,
    }


def logits(w, x):
    maps = run(w, x)
    summed = [maps[name].sum(axis=(-1, -2)) for name in ("start", "head_on", "first_mine", "last_mine", "last_theirs")]
    return sum(weight * value for weight, value in zip(w["w_output"], summed))


def sample_action(w, x, rng):
    z = logits(w, x)
    z = z - z.max()
    p = np.exp(z)
    return int(np.searchsorted(np.cumsum(p), rng.random() * p.sum()))
