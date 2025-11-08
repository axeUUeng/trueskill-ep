"""Tests for factor update functions."""

import math

from trueskill_ep.math.gaussian import Gaussian
from trueskill_ep.core.factors import outcome_message


def test_outcome_update_win():
    # Simple diff distribution (zero mean, unit variance)
    diff = Gaussian(0.0, 1.0)
    new_diff, msg = outcome_message(diff, outcome="win", draw_margin=0.0)
    # For a win, the posterior mean should be positive
    assert new_diff.mu > 0
    # Variance should decrease
    assert new_diff.sigma2 < diff.sigma2


def test_outcome_update_loss():
    diff = Gaussian(0.0, 1.0)
    new_diff, msg = outcome_message(diff, outcome="loss", draw_margin=0.0)
    # For a loss, the posterior mean should be negative
    assert new_diff.mu < 0
    assert new_diff.sigma2 < diff.sigma2