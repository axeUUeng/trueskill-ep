"""End-to-end smoke tests for the rating API."""

from trueskill_ep.core.ratings import rate


def test_rate_initializes_players():
    matches = [
        ("Alice", "Bob", "win"),
        ("Carol", "Bob", "loss"),
    ]
    ratings = rate(matches)
    # All three players should be present
    assert set(ratings.keys()) == {"Alice", "Bob", "Carol"}
    # All players should have non-null mean and std
    for r in ratings.values():
        assert r.mu is not None
        assert r.sigma is not None