"""Unit tests for Gaussian operations."""

import math

from trueskill_ep.math.gaussian import Gaussian


def test_canonical_conversion():
    mu, sigma2 = 10.0, 4.0
    g = Gaussian(mu, sigma2)
    tau, eta = g.to_canonical()
    g2 = Gaussian.from_canonical(tau, eta)
    assert math.isclose(g2.mu, mu)
    assert math.isclose(g2.sigma2, sigma2)


def test_multiply_and_divide():
    g1 = Gaussian(0.0, 1.0)
    g2 = Gaussian(1.0, 2.0)
    prod = g1 * g2
    # Product should have lower variance than each input
    assert prod.sigma2 < g1.sigma2 and prod.sigma2 < g2.sigma2
    div = prod / g2
    # Dividing by g2 should recover g1
    assert math.isclose(div.mu, g1.mu, rel_tol=1e-9)
    assert math.isclose(div.sigma2, g1.sigma2, rel_tol=1e-9)