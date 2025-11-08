"""Public rating API for the TrueSkill‑EP library.

This module exposes a convenient :func:`rate` function that takes a
sequence of matches and returns a dictionary mapping player IDs to
post‑match ratings. A rating is represented as a :class:`Rating`
dataclass with a mean (`mu`) and standard deviation (`sigma`). The
smaller the `sigma`, the more certain we are about the player's skill.

The current implementation provides a scaffold for the rating loop but
does not yet implement the full EP update logic. Users are welcome to
extend this function by integrating the factor graph machinery defined
in the other modules.

Example
-------

>>> matches = [
...     ("Alice", "Bob", "win"),
...     ("Alice", "Carol", "loss"),
... ]
>>> ratings = rate(matches)
>>> ratings["Alice"].mu  # doctest: +SKIP
25.0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Sequence, Tuple

from ..math.gaussian import Gaussian


@dataclass
class Rating:
    """Simple container for a player's skill estimate.

    Parameters
    ----------
    mu : float
        The mean of the player's skill distribution.
    sigma : float
        The standard deviation of the player's skill distribution.
    """

    mu: float
    sigma: float

    @property
    def sigma2(self) -> float:
        """Return the variance (σ²) of the rating."""
        return self.sigma ** 2

    def __repr__(self) -> str:
        return f"Rating(mu={self.mu:.2f}, sigma={self.sigma:.2f})"


def rate(
    matches: Sequence[Tuple[str, str, str]],
    *,
    mu0: float = 25.0,
    sigma0: float = 25.0 / 3.0,
    beta: float = 25.0 / 6.0,
    tau: float = 0.0,
    draw_probability: float = 0.10,
) -> Dict[str, Rating]:
    """Compute TrueSkill ratings for a series of matches.

    Parameters
    ----------
    matches : sequence of (playerA, playerB, outcome)
        An iterable of matches. Each match is a tuple of two player IDs
        and an outcome from the perspective of the first player:
        'win', 'loss', or 'draw'.
    mu0 : float, optional
        Prior mean for new players. Defaults to 25.0 (as in Xbox Live).
    sigma0 : float, optional
        Prior standard deviation for new players. Defaults to 25/3.
    beta : float, optional
        Performance standard deviation. Defaults to 25/6.
    tau : float, optional
        Dynamic factor controlling how quickly skills can drift over time.
        Setting this to zero disables drift. (Not yet implemented.)
    draw_probability : float, optional
        Target draw probability used to compute the draw margin. Defaults to
        0.10 (10%).

    Returns
    -------
    dict[str, Rating]
        Mapping of player IDs to their final ratings.

    Notes
    -----
    This function currently implements a placeholder update: it
    initializes all players with the prior and leaves their ratings
    unchanged. Integrate with the EP factor graph implementation to
    compute meaningful updates.
    """
    ratings: Dict[str, Rating] = {}
    # Initialize all players with the prior distribution
    for match in matches:
        player_a, player_b, outcome = match
        for player in (player_a, player_b):
            if player not in ratings:
                ratings[player] = Rating(mu=mu0, sigma=sigma0)
    # TODO: integrate EP updates here
    # For now, return the prior for all players
    return ratings