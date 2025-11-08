"""Minimal dataset loaders for Allsvenskan and SHL.

These helpers return pandas DataFrames with at least the columns:
    date, home_team, away_team, home_goals, away_goals, outcome

They are designed to work offline with tiny bundled samples under
`examples/data/`. Real-world loaders can be extended to fetch CSVs from
local caches or HTTP when network is available.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _ROOT / "examples" / "data"


def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def _add_outcome(df: pd.DataFrame) -> pd.DataFrame:
    def _row_outcome(r) -> str:
        if r["home_goals"] > r["away_goals"]:
            return "home_win"
        if r["home_goals"] < r["away_goals"]:
            return "away_win"
        return "draw"

    df = df.copy()
    df["outcome"] = df.apply(_row_outcome, axis=1)
    return df


def _filter_years(df: pd.DataFrame, year_from: int, year_to: int) -> pd.DataFrame:
    # Expect either a `season_id` like '2023' or a datetime `date`
    if "season_id" in df.columns:
        # Normalize season_id to int if possible, else string comparison
        def _season_year(x):
            try:
                return int(str(x).split("-")[0])
            except Exception:
                return None

        years = df["season_id"].map(_season_year)
        mask = (years >= year_from) & (years <= year_to)
        return df.loc[mask].reset_index(drop=True)
    # Fallback to date column (YYYY-MM-DD)
    dates = pd.to_datetime(df["date"], errors="coerce")
    mask = (dates.dt.year >= year_from) & (dates.dt.year <= year_to)
    return df.loc[mask].reset_index(drop=True)


def load_allsvenskan(year_from: int, year_to: int, *, path: Optional[str] = None) -> pd.DataFrame:
    """Load Allsvenskan matches within the given year range.

    If ``path`` is None, loads the bundled sample CSV. Otherwise, reads
    the CSV at ``path``.
    """
    csv_path = Path(path) if path is not None else _DATA_DIR / "allsvenskan_sample.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df = _ensure_columns(df)
    df = _add_outcome(df)
    df = _filter_years(df, year_from, year_to)
    return df


def load_shl(year_from: int, year_to: int, *, path: Optional[str] = None) -> pd.DataFrame:
    """Load SHL matches within the given year range.

    If ``path`` is None, loads the bundled sample CSV. Otherwise, reads
    the CSV at ``path``.
    """
    csv_path = Path(path) if path is not None else _DATA_DIR / "shl_sample.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df = _ensure_columns(df)
    df = _add_outcome(df)
    df = _filter_years(df, year_from, year_to)
    return df

