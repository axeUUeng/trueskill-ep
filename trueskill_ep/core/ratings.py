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
from typing import DefaultDict, Dict, Iterable, Mapping, Sequence, Tuple

from ..math.gaussian import Gaussian
from ..math.truncnorm import V, W, V_interval, W_interval, draw_margin
from ..logging_utils import get_logger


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


logger = get_logger()


def rate(
    matches: Sequence[Tuple[str, str, str]],
    *,
    mu0: float = 25.0,
    sigma0: float = 25.0 / 3.0,
    beta: float = 25.0 / 6.0,
    tau: float = 0.0,
    draw_probability: float = 0.10,
    ep_passes: int = 1,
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
    margin = draw_margin(beta, draw_probability)
    try:
        total = len(matches)  # type: ignore[arg-type]
    except Exception:
        total = None
    logger.info(
        "rate(): matches=%s beta=%.3f draw_prob=%.3f margin=%.3f ep_passes=%d",
        str(total) if total is not None else "?",
        beta,
        draw_probability,
        margin,
        ep_passes,
    )

    # Initialize new players
    def ensure(player: str) -> Rating:
        if player not in ratings:
            ratings[player] = Rating(mu=mu0, sigma=sigma0)
        return ratings[player]

    # Single-match EP updates for two teams treated as single players
    for _ in range(max(1, ep_passes)):
        for player_a, player_b, outcome in matches:
            ra = ensure(player_a)
            rb = ensure(player_b)

            mu_a, mu_b = ra.mu, rb.mu
            s2_a, s2_b = ra.sigma2, rb.sigma2
            c2 = s2_a + s2_b + 2 * (beta ** 2)
            c = c2 ** 0.5

            mu_diff = mu_a - mu_b
            if outcome == "win":
                z = (mu_diff - margin) / c
                v = V(z)
                w = W(z)
            elif outcome == "loss":
                z = (-mu_diff - margin) / c
                v = -V(z)
                w = W(z)
            elif outcome == "draw":
                za = (-margin - mu_diff) / c
                zb = (margin - mu_diff) / c
                v = V_interval(za, zb)
                w = W_interval(za, zb)
            else:
                raise ValueError("Outcome must be 'win', 'loss', or 'draw'")

            # Mean updates
            mu_a_new = mu_a + (s2_a / c) * v
            mu_b_new = mu_b - (s2_b / c) * v
            # Variance updates
            s2_a_new = s2_a * (1 - (s2_a / c2) * w)
            s2_b_new = s2_b * (1 - (s2_b / c2) * w)

            # Guard positivity
            eps = 1e-12
            s2_a_new = max(s2_a_new, eps)
            s2_b_new = max(s2_b_new, eps)

        ratings[player_a] = Rating(mu=mu_a_new, sigma=s2_a_new ** 0.5)
        ratings[player_b] = Rating(mu=mu_b_new, sigma=s2_b_new ** 0.5)
        logger.debug(
            "update: %s vs %s outcome=%s | mu_a=%.3f->%.3f mu_b=%.3f->%.3f",
            player_a,
            player_b,
            outcome,
            mu_a,
            ratings[player_a].mu,
            mu_b,
            ratings[player_b].mu,
        )

    logger.info("rate(): finished; players=%d", len(ratings))
    return ratings


def rate_season(
    matches: Iterable[Tuple[str, str, str, str]],
    *,
    mu0: float = 25.0,
    sigma0: float = 25.0 / 3.0,
    beta: float = 25.0 / 6.0,
    draw_probability: float = 0.10,
    ep_passes: int = 1,
) -> Dict[str, Dict[str, Rating]]:
    """Compute TrueSkill ratings separately per season.

    Parameters
    ----------
    matches : iterable of (season_id, teamA, teamB, outcome)
        Outcome is one of 'win', 'loss', or 'draw' from team A's perspective.
    Returns
    -------
    dict
        Mapping season_id -> { team -> Rating }.
    """
    per_season: Dict[str, list[Tuple[str, str, str]]] = {}
    for season_id, a, b, outcome in matches:
        per_season.setdefault(season_id, []).append((a, b, outcome))

    results: Dict[str, Dict[str, Rating]] = {}
    logger.info("rate_season(): seasons=%d", len(per_season))
    for season_id in sorted(per_season.keys()):
        ratings = rate(
            per_season[season_id],
            mu0=mu0,
            sigma0=sigma0,
            beta=beta,
            draw_probability=draw_probability,
            ep_passes=ep_passes,
        )
        results[season_id] = ratings
        logger.info("rate_season(): season=%s teams=%d", season_id, len(ratings))
    return results


def rate_stream(
    matches: Iterable[Tuple[object, str, str, str]],
    *,
    mu0: float = 25.0,
    sigma0: float = 25.0 / 3.0,
    beta: float = 25.0 / 6.0,
    draw_probability: float = 0.10,
) -> Dict[str, list[Tuple[object, Rating]]]:
    """Incrementally update ratings in chronological order and record history.

    Parameters
    ----------
    matches : iterable of (date, teamA, teamB, outcome)
        ``date`` can be any sortable object (e.g., pandas.Timestamp or str).
        Outcome is one of 'win', 'loss', or 'draw' from A's perspective.

    Returns
    -------
    dict
        Mapping team -> list of (date, Rating) pairs in the order processed.
    """
    margin = draw_margin(beta, draw_probability)
    ratings: Dict[str, Rating] = {}
    history: Dict[str, list[Tuple[object, Rating]]] = {}

    def ensure(team: str) -> Rating:
        r = ratings.get(team)
        if r is None:
            r = Rating(mu=mu0, sigma=sigma0)
            ratings[team] = r
        return r

    # Sort matches by date (best effort)
    try:
        matches = sorted(matches, key=lambda x: x[0])
    except Exception:
        matches = list(matches)
    total = len(matches)
    logger.info(
        "rate_stream(): matches=%d beta=%.3f draw_prob=%.3f margin=%.3f",
        total,
        beta,
        draw_probability,
        margin,
    )

    for i, (date, a, b, outcome) in enumerate(matches, 1):
        ra = ensure(a)
        rb = ensure(b)

        mu_a, mu_b = ra.mu, rb.mu
        s2_a, s2_b = ra.sigma2, rb.sigma2
        c2 = s2_a + s2_b + 2 * (beta ** 2)
        c = c2 ** 0.5
        mu_diff = mu_a - mu_b

        if outcome == "win":
            z = (mu_diff - margin) / c
            v, w = V(z), W(z)
        elif outcome == "loss":
            z = (-mu_diff - margin) / c
            v, w = -V(z), W(z)
        elif outcome == "draw":
            za = (-margin - mu_diff) / c
            zb = (margin - mu_diff) / c
            v, w = V_interval(za, zb), W_interval(za, zb)
        else:
            raise ValueError("Outcome must be 'win', 'loss', or 'draw'")

        mu_a = mu_a + (s2_a / c) * v
        mu_b = mu_b - (s2_b / c) * v
        s2_a = max(s2_a * (1 - (s2_a / c2) * w), 1e-12)
        s2_b = max(s2_b * (1 - (s2_b / c2) * w), 1e-12)

        ratings[a] = Rating(mu=mu_a, sigma=s2_a ** 0.5)
        ratings[b] = Rating(mu=mu_b, sigma=s2_b ** 0.5)
        logger.debug(
            "[%s] %s vs %s outcome=%s | mu_a=%.3f mu_b=%.3f",
            str(date),
            a,
            b,
            outcome,
            ratings[a].mu,
            ratings[b].mu,
        )
        if i % 50 == 0 or i == total:
            logger.info("rate_stream(): processed %d/%d matches", i, total)

        history.setdefault(a, []).append((date, ratings[a]))
        history.setdefault(b, []).append((date, ratings[b]))

    logger.info("rate_stream(): finished; teams=%d", len(history))
    return history
