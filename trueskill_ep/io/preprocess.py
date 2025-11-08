"""Preprocessing utilities for TrueSkill‑EP datasets.

The loaders in :mod:`datasets` may return raw data that require minor
cleaning or restructuring before being fed to the rating engine. This
module provides helper functions to transform those raw records into
the canonical ``(teamA, teamB, outcome, date)`` format expected by the
rating loop. For now these functions act as placeholders and should
be customised to your dataset.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple, Union


def to_match_tuples(
    raw_records: Iterable[Tuple], *,
    winner_col: int = 0,
    loser_col: int = 1,
    date_col: int = -1,
) -> List[Tuple[str, str, str, str]]:
    """Convert raw match rows into canonical match tuples.

    Parameters
    ----------
    raw_records : iterable
        Iterable of raw row tuples. Each row should contain the winner,
        loser and optionally a date at the specified column indices.
    winner_col : int, optional
        Index of the winner in each row. Defaults to 0.
    loser_col : int, optional
        Index of the loser in each row. Defaults to 1.
    date_col : int, optional
        Index of the date in each row. Defaults to the last column.

    Returns
    -------
    list of tuple
        List of ``(winner, loser, 'win', date)`` tuples. The outcome is
        always set to 'win' for the first player.
    """
    matches: List[Tuple[str, str, str, str]] = []
    for row in raw_records:
        winner = row[winner_col]
        loser = row[loser_col]
        date = row[date_col] if date_col >= 0 else row[date_col]
        matches.append((winner, loser, "win", date))
    return matches