"""Dataset loaders for TrueSkill‑EP.

This module contains helper functions for loading real‑world match
datasets into a canonical format usable by the rating API. Each loader
returns an iterable of tuples ``(playerA, playerB, outcome, date)`` or
``(teamA, teamB, outcome, date)``. The outcome is relative to the first
player/team and should be one of 'win', 'loss' or 'draw'.

To keep the core library lightweight and free of large datasets, these
functions either download small sample CSV files or expect the user to
provide paths to downloaded data. Feel free to extend this module
with additional loaders for your favourite sport or game.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import pandas as pd


def load_tennis_atp(year: int, *, csv_path: Optional[str] = None) -> List[Tuple[str, str, str, str]]:
    """Load men's tennis matches from Jeff Sackmann's ATP dataset.

    Parameters
    ----------
    year : int
        Year of the matches to load. The ATP dataset is organised by
        year. See https://github.com/JeffSackmann/tennis_atp for details.
    csv_path : str, optional
        Optional path to a CSV file of ATP matches. If not provided,
        this function attempts to download a small sample dataset from
        the repository at runtime. Internet access may be required.

    Returns
    -------
    list of tuple
        Each tuple is ``(winner_name, loser_name, 'win', date)``.
    """
    raise NotImplementedError(
        "ATP loader not implemented. Please download the data manually and implement this loader."
    )


def load_football_international(*, csv_path: Optional[str] = None) -> List[Tuple[str, str, str, str]]:
    """Load international football (soccer) matches.

    The Football-Data dataset or World Football Elo ratings are good
    sources for international match results. This loader should read
    matches into a format where teams are identified by name and the
    outcome is relative to the home team.

    Parameters
    ----------
    csv_path : str, optional
        Path to a CSV file containing match results. The expected
        columns are ``home_team, away_team, home_goals, away_goals, date``.
        If not provided, a NotImplementedError is raised.

    Returns
    -------
    list of tuple
        Each tuple is ``(home_team, away_team, outcome, date)``, where
        outcome is 'win', 'loss' or 'draw' from the home team's
        perspective.
    """
    raise NotImplementedError(
        "Football loader not implemented. Please provide a CSV path and implement this function."
    )


def load_opendota(sample_size: int = 1000) -> List[Tuple[List[str], List[str], str, str]]:
    """Load a sample of Dota 2 matches with team compositions.

    This is a placeholder for an OpenDota API-based loader. You may
    implement this using the OpenDota public API or by downloading a
    dataset from Kaggle.

    Parameters
    ----------
    sample_size : int, optional
        Number of matches to sample. Defaults to 1000.

    Returns
    -------
    list of tuple
        Each tuple is ``(teamA_players, teamB_players, outcome, date)``.
    """
    raise NotImplementedError(
        "OpenDota loader not implemented. Please implement this function using OpenDota API."
    )