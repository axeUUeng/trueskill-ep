"""Synthetic tests for the rating driver using 1v1 matches."""

from trueskill_ep.core.ratings import rate, Rating


def test_winner_mean_increases_and_sigma_decreases():
    matches = [("A", "B", "win")] * 8
    ratings = rate(matches, ep_passes=1)
    ra = ratings["A"]
    rb = ratings["B"]
    # Winner mean higher than loser
    assert ra.mu > rb.mu
    # Active players should have reduced uncertainty
    assert ra.sigma < 25.0 / 3.0
    assert rb.sigma < 25.0 / 3.0
    # Variances remain positive
    assert ra.sigma > 0 and rb.sigma > 0

