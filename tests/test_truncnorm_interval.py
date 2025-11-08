"""Additional tests for two-sided truncated normal utilities."""

import numpy as np

from trueskill_ep.math.truncnorm import V_interval, W_interval


def test_v_interval_symmetry_zero_centered():
    # For a symmetric interval [-a, a] around 0, V should be ~ 0
    a_vals = np.array([0.1, 0.5, 1.0, 2.0, 4.0])
    z_a = -a_vals
    z_b = a_vals
    v = V_interval(z_a, z_b)
    assert np.allclose(v, 0.0, atol=1e-8)


def test_w_interval_finite_and_updates_variance():
    # W for an interval should be finite and yield a positive variance multiplier (1 - W)
    a_vals = np.array([0.1, 0.5, 1.0, 2.0])
    z_a = -a_vals
    z_b = a_vals
    w = W_interval(z_a, z_b)
    assert np.all(np.isfinite(w))
    # The EP variance update uses factor (1 - W); ensure it stays positive
    assert np.all(1.0 - w > 0.0)
