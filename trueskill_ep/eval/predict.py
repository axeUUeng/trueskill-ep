"""Prediction and evaluation utilities for TrueSkill‑EP.

This module provides functions to compute win probabilities based on
players' ratings and to evaluate predictive performance using
logarithmic and Brier scores. These metrics can help you compare the
quality of different rating systems (e.g. Elo vs. TrueSkill).
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

from ..core.ratings import Rating


def win_probability(rating_a: Rating, rating_b: Rating, beta: float) -> float:
    """Compute the probability that player A beats player B.

    Under the TrueSkill model the performance difference between two
    players is normally distributed with mean ``rating_a.mu - rating_b.mu``
    and variance ``2*beta**2 + rating_a.sigma**2 + rating_b.sigma**2`` (the
    sigma terms vanish if you ignore uncertainty in skills). We can
    approximate the win probability as the CDF of this normal at zero.

    Parameters
    ----------
    rating_a : Rating
        Rating of player A.
    rating_b : Rating
        Rating of player B.
    beta : float
        Performance standard deviation. Defaults to the same β used during
        rating updates.

    Returns
    -------
    float
        Probability that A beats B (excluding draws).
    """
    mean_diff = rating_a.mu - rating_b.mu
    variance = 2 * beta ** 2 + rating_a.sigma ** 2 + rating_b.sigma ** 2
    # Standard deviation of the difference
    std = math.sqrt(variance)
    # P(A > B) = Φ(mean_diff / std)
    from scipy.stats import norm
    return norm.cdf(mean_diff / std)


def brier_score(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    """Compute the Brier score for binary predictions.

    Parameters
    ----------
    probs : sequence of float
        Predicted probabilities for the positive outcome (e.g., A wins).
    outcomes : sequence of int
        Actual outcomes coded as 1 for a win and 0 for a loss.

    Returns
    -------
    float
        The mean Brier score. Lower is better.
    """
    if len(probs) != len(outcomes):
        raise ValueError("probs and outcomes must have the same length")
    squared_errors = [(p - o) ** 2 for p, o in zip(probs, outcomes)]
    return sum(squared_errors) / len(squared_errors)