"""Smoke tests for dataset loaders."""

import pandas as pd

from trueskill_ep.io.datasets import load_allsvenskan, load_shl


def _check_df(df: pd.DataFrame):
    cols = {"date", "home_team", "away_team", "home_goals", "away_goals", "outcome"}
    assert cols.issubset(df.columns)
    assert not df.empty
    assert set(df["outcome"].unique()) <= {"home_win", "away_win", "draw"}


def test_load_allsvenskan_sample():
    df = load_allsvenskan(2023, 2024)
    _check_df(df)


def test_load_shl_sample():
    df = load_shl(2023, 2024)
    _check_df(df)

