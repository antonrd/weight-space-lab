"""Tests of the forward pass using simple test kernels. No attempt's weights are loaded here."""
import numpy as np

import flood_network as fn


def test_kernel_reads_the_expected_offset():
    x = np.zeros((10, 10))
    x[4, 5] = 1.0
    kernel = np.zeros((1, 3, 3))
    kernel[0, 2, 1] = 100.0  # Row offset +1: each cell reads the cell below it.
    out = fn.conv([fn.pad(x, 0.0)], kernel, -50.0)
    assert out[3, 5] > 0.99
    assert (out > 0).sum() == 1


def test_padding_values_reach_the_edge():
    x = np.zeros((10, 10))
    kernel = np.zeros((1, 3, 3))
    kernel[0, 0, 1] = 100.0  # Row offset -1: the top row reads beyond the board.
    assert (fn.conv([fn.pad(x, 1.0)], kernel, -50.0)[0] > 0.99).all()
    assert (fn.conv([fn.pad(x, 1.0)], kernel, -50.0)[1:] < -0.99).all()


def test_tied_weights_apply_per_move():
    x = np.zeros((4, 10, 10))
    x[2, 7, 7] = 1.0
    kernel = np.zeros((1, 3, 3))
    kernel[0, 1, 1] = 100.0
    out = fn.conv([fn.pad(x, 0.0)], kernel, -50.0)
    assert out.shape == (4, 10, 10)
    assert out[2, 7, 7] > 0.99
    assert (out > 0).sum() == 1


def test_board_channels():
    x = np.zeros(400)
    x[(3 * 10 + 4) * 4 + fn.OPPONENT] = 1.0
    channels = fn.board(x)
    assert channels[fn.OPPONENT][4, 5] == 1.0  # Padded, so row 3, column 4 sits one further along.
    assert channels[fn.ME].sum() == 0


def test_weight_count():
    assert fn.weight_count() == 203


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
