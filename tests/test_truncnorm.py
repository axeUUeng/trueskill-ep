"""Tests for truncated normal utility functions."""

import numpy as np

from trueskill_ep.math.truncnorm import V, W, draw_margin


def test_v_and_w_shapes():
    z = np.array([-3.0, 0.0, 2.0])
    v = V(z)
    w = W(z)
    assert v.shape == z.shape
    assert w.shape == z.shape
    # V should be finite and non-negative
    assert np.all(np.isfinite(v))
    assert np.all(v >= 0)
    # W should be finite
    assert np.all(np.isfinite(w))


def test_draw_margin():
    beta = 4.0
    p_draw = 0.10
    m = draw_margin(beta, p_draw)
    # Check that m is positive and scales with beta
    assert m > 0
    m2 = draw_margin(2 * beta, p_draw)
    assert m2 > m