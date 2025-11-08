"""
API client utilities for fetching and caching Allsvenskan and SHL match data.

Features
- Cache-first, retry-safe HTTP requests
- Local cache under `data/` at the repo root
- Tidy DataFrame loaders for immediate use
- Optional multi-season loaders that auto-merge and (optionally) persist CSVs

Note: Network access may be disabled in some environments. These
functions are safe to import; they only perform HTTP on call.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Optional, Dict

import pandas as pd

import requests  # type: ignore

from ..logging_utils import get_logger

logger = get_logger()


# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = _ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

SHL_DIR = DATA_DIR / "shl"
SHL_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def _require_requests():
    if requests is None:  # type: ignore
        raise RuntimeError(
            "The 'requests' package is required for HTTP fetching. "
            "Please install it (e.g., add to pyproject dependencies)."
        )


def _download_json(url: str, cache_path: Path, force_refresh: bool = False) -> dict:
    """Download JSON from URL with retry and caching.

    Parameters
    - url: HTTP endpoint returning JSON
    - cache_path: local file where JSON is cached
    - force_refresh: when True, ignore cache and re-download
    """
    if cache_path.exists() and not force_refresh:
        logger.info("Serving cached JSON: %s", cache_path)
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    _require_requests()

    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            logger.info("Downloading %s (attempt %d)", url, attempt + 1)
            resp = requests.get(url, timeout=20)  # type: ignore[attr-defined]
            resp.raise_for_status()
            data = resp.json()
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            logger.info("Cached JSON response to %s", cache_path)
            return data
        except Exception as e:  # requests exceptions or JSON errors
            last_err = e
            if attempt < 2:
                time.sleep(2)
            else:
                break
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


# (Removed) Allsvenskan football-data.co.uk loader to avoid unreliable source


# ---------------------------------------------------------------------------
# SHL: official API (frontend stats)
# ---------------------------------------------------------------------------
def fetch_shl_json(season: str, force_refresh: bool = False) -> dict:
    """Fetch SHL match data for a given season (e.g. '2023-2024').

    Uses an SHL statistics endpoint consumed by their frontend.
    """
    cache_path = SHL_DIR / f"shl_{season}.json"
    url = f"https://api.shl.se/rest/v1/statistics/games?season={season}"
    logger.info("Fetching SHL JSON season=%s", season)
    return _download_json(url, cache_path, force_refresh)


def load_shl_df(season: str, force_refresh: bool = False) -> pd.DataFrame:
    """Return SHL match results as a tidy DataFrame for one season.

    Output columns: season_id, date, home_team, away_team, home_goals, away_goals, outcome
    """
    data = fetch_shl_json(season, force_refresh)
    # The structure may vary slightly; handle the common /games shape
    games = data["games"] if isinstance(data, dict) and "games" in data else data
    df = pd.DataFrame(games)
    df = df.rename(
        columns={
            "homeTeamName": "home_team",
            "awayTeamName": "away_team",
            "homeTeamScore": "home_goals",
            "awayTeamScore": "away_goals",
            "startDateTime": "date",
        }
    )
    df["season_id"] = season
    def _row_outcome(r) -> str:
        try:
            if r["home_goals"] > r["away_goals"]:
                return "home_win"
            if r["home_goals"] < r["away_goals"]:
                return "away_win"
            return "draw"
        except Exception:
            return "draw"

    df["outcome"] = df.apply(_row_outcome, axis=1)
    out = df[["season_id", "date", "home_team", "away_team", "home_goals", "away_goals", "outcome"]].copy()
    logger.info(
        "load_shl_df(): season=%s rows=%d columns=%s",
        season,
        len(out),
        ",".join(out.columns),
    )
    return out


def load_shl_df_many(
    seasons: Iterable[str], *, force_refresh: bool = False, save_path: Optional[str | Path] = None
) -> pd.DataFrame:
    """Load and merge multiple SHL seasons into a single DataFrame.

    If ``save_path`` is provided, write the merged CSV to that path.
    """
    seasons = list(seasons)
    frames = [load_shl_df(s, force_refresh=force_refresh) for s in seasons]
    if not frames:
        return pd.DataFrame(columns=["season_id", "date", "home_team", "away_team", "home_goals", "away_goals", "outcome"])
    merged = pd.concat(frames, ignore_index=True)
    with pd.option_context("mode.chained_assignment", None):
        try:
            merged["_dt"] = pd.to_datetime(merged["date"], errors="coerce")
            merged = merged.sort_values(["season_id", "_dt"]).drop(columns=["_dt"])  # type: ignore[arg-type]
        except Exception:
            pass
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(save_path, index=False)
        logger.info("Persisted merged SHL CSV to %s", save_path)
    logger.info("load_shl_df_many(): seasons=%s rows=%d", ",".join(seasons), len(merged))
    return merged


# ---------------------------------------------------------------------------
# SHL via Eliteprospects API (Swagger: esmg/Eliteprospects/1.0)
# ---------------------------------------------------------------------------
def fetch_shl_eliteprospects(
    season: str | int,
    *,
    league: str = "SHL",
    api_key: Optional[str] = None,
    base_url: str = "https://api.eliteprospects.com/v1",
    force_refresh: bool = False,
    page_size: int = 100,
) -> list[dict]:
    """Fetch SHL games from Eliteprospects and cache the raw JSON list.

    Requirements
    - Provide an API key via `api_key` or env var `ELITEPROSPECTS_API_KEY`.

    Assumptions
    - Endpoint shape similar to: GET {base_url}/games?league=SHL&season=2023-2024&page=1&limit=100
    - Response shape either a list or an object with `data`/`games` and optional `meta.totalPages`.
    """
    import os

    _require_requests()

    season_str = str(season)
    cache_path = SHL_DIR / f"eliteprospects_{league.lower()}_{season_str}.json"
    if cache_path.exists() and not force_refresh:
        logger.info("Serving cached Eliteprospects data: %s", cache_path)
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    key = api_key or os.getenv("ELITEPROSPECTS_API_KEY")
    if not key:
        raise RuntimeError(
            "Missing Eliteprospects API key. Set ELITEPROSPECTS_API_KEY or pass api_key."
        )

    url = base_url.rstrip("/") + "/games"
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
    }

    def _req(p: dict) -> dict | list:
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                logger.info("Eliteprospects request attempt=%d params=%s", attempt + 1, p)
                r = requests.get(url, headers=headers, params=p, timeout=30)  # type: ignore[attr-defined]
                r.raise_for_status()
                return r.json()
            except Exception as e:
                last_err = e
                if attempt < 2:
                    time.sleep(2)
        raise RuntimeError(f"Failed to fetch {url}: {last_err}")

    all_items: list[dict] = []
    page = 1
    while True:
        params = {
            "league": league,
            "season": season_str,
            "page": page,
            "limit": page_size,
        }
        payload = _req(params)
        if isinstance(payload, dict):
            items = payload.get("data") or payload.get("games") or payload.get("items") or []
        else:
            items = payload
        if not items:
            break
        if not isinstance(items, list):
            raise RuntimeError("Unexpected Eliteprospects payload shape: items is not a list")
        all_items.extend(items)

        total_pages = None
        if isinstance(payload, dict):
            meta = payload.get("meta") or {}
            total_pages = meta.get("totalPages") or meta.get("total_pages")
        if total_pages is not None and page >= int(total_pages):
            break
        if len(items) < page_size:
            break
        page += 1

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(all_items, f, indent=2)
    logger.info(
        "Fetched Eliteprospects season=%s league=%s games=%d",
        season_str,
        league,
        len(all_items),
    )
    return all_items


def load_shl_df_eliteprospects(
    season: str | int,
    *,
    league: str = "SHL",
    api_key: Optional[str] = None,
    base_url: str = "https://api.eliteprospects.com/v1",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Return SHL matches via Eliteprospects as a tidy DataFrame.

    Columns: season_id, date, home_team, away_team, home_goals, away_goals, outcome
    """
    games = fetch_shl_eliteprospects(
        season,
        league=league,
        api_key=api_key,
        base_url=base_url,
        force_refresh=force_refresh,
    )

    def _coalesce(d: dict, keys: list[str], default=None):
        for k in keys:
            if isinstance(d, dict) and k in d and d[k] is not None:
                return d[k]
        return default

    rows = []
    for g in games:
        home_team = _coalesce(
            g,
            [
                "home_team",
                "homeTeam",
                "homeTeamName",
                "home_name",
                "home",
                "homeTeamShortName",
                "home_team_name",
            ],
        )
        away_team = _coalesce(
            g,
            [
                "away_team",
                "awayTeam",
                "awayTeamName",
                "away_name",
                "away",
                "awayTeamShortName",
                "away_team_name",
            ],
        )
        home_goals = _coalesce(g, ["home_score", "homeGoals", "homeTeamScore", "home_score_total"]) or 0
        away_goals = _coalesce(g, ["away_score", "awayGoals", "awayTeamScore", "away_score_total"]) or 0
        date = _coalesce(g, ["start_time", "startTime", "startDateTime", "gameDate", "date"]) or ""

        rows.append(
            {
                "season_id": str(season),
                "date": str(date) if date is not None else "",
                "home_team": str(home_team) if home_team is not None else None,
                "away_team": str(away_team) if away_team is not None else None,
                "home_goals": int(home_goals) if pd.notna(home_goals) else 0,
                "away_goals": int(away_goals) if pd.notna(away_goals) else 0,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(
            columns=["season_id", "date", "home_team", "away_team", "home_goals", "away_goals", "outcome"]
        )

    df["outcome"] = df.apply(
        lambda r: "home_win" if r["home_goals"] > r["away_goals"] else (
            "away_win" if r["home_goals"] < r["away_goals"] else "draw"
        ),
        axis=1,
    )
    out = df[["season_id", "date", "home_team", "away_team", "home_goals", "away_goals", "outcome"]]
    logger.info(
        "load_shl_df_eliteprospects(): league=%s season=%s rows=%d",
        league,
        season,
        len(out),
    )
    return out


# ---------------------------------------------------------------------------
# SHL via Sportradar Global Ice Hockey API
# Docs: https://developer.sportradar.com/ice-hockey/reference/global-ice-hockey-overview
# ---------------------------------------------------------------------------
def fetch_shl_sportradar_schedule(
    *,
    tournament_id: str,
    season_id: str,
    api_key: Optional[str] = None,
    base_url: str = "https://api.sportradar.com/icehockey",
    access_level: str = "trial",
    version: str = "v2",
    language: str = "en",
    force_refresh: bool = False,
) -> dict:
    """Fetch and cache the Sportradar schedule for a tournament season.

    Parameters
    - tournament_id: Sportradar tournament URN/id (e.g., SHL tournament)
    - season_id: Sportradar season URN/id for that tournament
    - api_key: API key string or via env var SPORTRADAR_API_KEY
    - Path shape assumed: {base_url}/{access_level}/{version}/{language}/tournaments/{tournament_id}/seasons/{season_id}/schedules.json
    """
    import os

    _require_requests()

    key = api_key or os.getenv("SPORTRADAR_API_KEY")
    if not key:
        raise RuntimeError("Missing Sportradar API key. Set SPORTRADAR_API_KEY or pass api_key.")

    url = (
        f"{base_url.rstrip('/')}/{access_level}/{version}/{language}/"
        f"tournaments/{tournament_id}/seasons/{season_id}/schedules.json"
    )

    cache_name = f"sportradar_{tournament_id}_{season_id}.json"
    cache_path = SHL_DIR / cache_name
    if cache_path.exists() and not force_refresh:
        logger.info("Serving cached Sportradar schedule: %s", cache_path)
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            logger.info(
                "Fetching Sportradar schedule tournament=%s season=%s attempt=%d",
                tournament_id,
                season_id,
                attempt + 1,
            )
            r = requests.get(url, params={"api_key": key}, timeout=30)  # type: ignore[attr-defined]
            r.raise_for_status()
            data = r.json()
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            logger.info("Cached Sportradar schedule to %s", cache_path)
            return data
        except Exception as e:
            last_err = e
            if attempt < 2:
                time.sleep(2)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def load_shl_df_sportradar(
    *,
    tournament_id: str,
    season_id: str,
    api_key: Optional[str] = None,
    base_url: str = "https://api.sportradar.com/icehockey",
    access_level: str = "trial",
    version: str = "v2",
    language: str = "en",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Normalize Sportradar schedule to a tidy SHL DataFrame.

    Output: season_id, date, home_team, away_team, home_goals, away_goals, outcome
    """
    payload = fetch_shl_sportradar_schedule(
        tournament_id=tournament_id,
        season_id=season_id,
        api_key=api_key,
        base_url=base_url,
        access_level=access_level,
        version=version,
        language=language,
        force_refresh=force_refresh,
    )

    # Common Sportradar schedule shapes tend to expose events under keys like
    # `sport_events`, `schedules`, or similar. We’ll coalesce defensively.
    events = []
    if isinstance(payload, dict):
        for k in ("sport_events", "schedules", "events"):
            if k in payload and isinstance(payload[k], list):
                events = payload[k]
                break
        if not events and "season_schedules" in payload:
            # Some variants nest per round/day; flatten lists
            maybe_list = payload["season_schedules"]
            if isinstance(maybe_list, list):
                for entry in maybe_list:
                    evs = entry.get("sport_events") if isinstance(entry, dict) else None
                    if isinstance(evs, list):
                        events.extend(evs)
    elif isinstance(payload, list):
        events = payload

    rows = []
    for ev in events:
        # Try to parse basic fields
        start = None
        if isinstance(ev, dict):
            # Typical keys: scheduled, start_time
            start = ev.get("scheduled") or ev.get("start_time") or ev.get("start") or ev.get("date")

            # Competitors with qualifiers home/away
            comps = ev.get("competitors") if isinstance(ev.get("competitors"), list) else None
            home_name = None
            away_name = None
            if comps:
                for c in comps:
                    try:
                        qual = (c.get("qualifier") or "").lower()
                        name = c.get("name") or c.get("abbreviation") or c.get("id")
                        if qual == "home":
                            home_name = name
                        elif qual == "away":
                            away_name = name
                    except Exception:
                        continue

            status = ev.get("sport_event_status") if isinstance(ev.get("sport_event_status"), dict) else {}
            # Common hockey keys: home_score, away_score; fallbacks to totals
            home_goals = status.get("home_score") or status.get("home") or status.get("home_points")
            away_goals = status.get("away_score") or status.get("away") or status.get("away_points")

            def _as_int(x):
                try:
                    return int(x)
                except Exception:
                    return None

            hg = _as_int(home_goals)
            ag = _as_int(away_goals)

            # Only include finished games with scores
            if hg is None or ag is None:
                continue

            rows.append(
                {
                    "season_id": str(season_id),
                    "date": str(start or ""),
                    "home_team": None if home_name is None else str(home_name),
                    "away_team": None if away_name is None else str(away_name),
                    "home_goals": hg,
                    "away_goals": ag,
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(
            columns=["season_id", "date", "home_team", "away_team", "home_goals", "away_goals", "outcome"]
        )

    df["outcome"] = df.apply(
        lambda r: (
            "home_win" if r["home_goals"] > r["away_goals"] else (
                "away_win" if r["home_goals"] < r["away_goals"] else "draw"
            )
        ),
        axis=1,
    )
    out = df[["season_id", "date", "home_team", "away_team", "home_goals", "away_goals", "outcome"]]
    logger.info(
        "load_shl_df_sportradar(): tournament=%s season=%s rows=%d",
        tournament_id,
        season_id,
        len(out),
    )
    return out
# ---------------------------------------------------------------------------
# Allsvenskan official API (fixtures/results via public endpoints)
# ---------------------------------------------------------------------------

ALLSVENSKAN_API_DIR = DATA_DIR / "allsvenskan_api"
ALLSVENSKAN_API_DIR.mkdir(exist_ok=True)


def _fetch_allsvenskan_bootstrap(force_refresh: bool = False) -> dict:
    file_path = ALLSVENSKAN_API_DIR / "bootstrap-static.json"
    if file_path.exists() and not force_refresh:
        logger.info("Serving cached Allsvenskan bootstrap: %s", file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    _require_requests()
    url = "https://fantasy.allsvenskan.se/api/bootstrap-static/"
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            logger.info("Fetching Allsvenskan bootstrap attempt=%d", attempt + 1)
            r = requests.get(url, timeout=30)  # type: ignore[attr-defined]
            r.raise_for_status()
            data = r.json()
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            logger.info("Cached Allsvenskan bootstrap to %s", file_path)
            return data
        except Exception as e:
            last_err = e
            if attempt < 2:
                time.sleep(2)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def _fetch_allsvenskan_fixtures(force_refresh: bool = False) -> list[dict]:
    file_path = ALLSVENSKAN_API_DIR / "fixtures.json"
    if file_path.exists() and not force_refresh:
        logger.info("Serving cached Allsvenskan fixtures: %s", file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    _require_requests()
    url = "https://fantasy.allsvenskan.se/api/fixtures/"
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            logger.info("Fetching Allsvenskan fixtures attempt=%d", attempt + 1)
            r = requests.get(url, timeout=30)  # type: ignore[attr-defined]
            r.raise_for_status()
            data = r.json()
            if not isinstance(data, list):
                raise RuntimeError("Unexpected fixtures payload shape")
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            logger.info("Cached Allsvenskan fixtures to %s", file_path)
            return data
        except Exception as e:
            last_err = e
            if attempt < 2:
                time.sleep(2)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def load_allsvenskan_api_df(season: int, force_refresh: bool = False) -> pd.DataFrame:
    """Return Allsvenskan match results for a season from the official API.

    Output columns: season_id, date, home_team, away_team, home_goals, away_goals, outcome
    """
    bootstrap = _fetch_allsvenskan_bootstrap(force_refresh=force_refresh)
    fixtures = _fetch_allsvenskan_fixtures(force_refresh=force_refresh)

    teams = bootstrap.get("teams", []) if isinstance(bootstrap, dict) else []
    id_to_name: Dict[int, str] = {}
    for t in teams:
        try:
            id_to_name[int(t.get("id"))] = str(t.get("name"))
        except Exception:
            continue

    df = pd.DataFrame(fixtures)
    with pd.option_context("mode.chained_assignment", None):
        try:
            df["_dt"] = pd.to_datetime(df.get("kickoff_time"), errors="coerce")
        except Exception:
            df["_dt"] = pd.NaT
    if season is not None:
        try:
            df = df.loc[df["_dt"].dt.year == season]
        except Exception:
            pass

    def _to_int(x):
        try:
            return int(x)
        except Exception:
            return None

    df = df.assign(
        home_id=df.get("team_h"),
        away_id=df.get("team_a"),
        home_goals=df.get("team_h_score").map(_to_int),
        away_goals=df.get("team_a_score").map(_to_int),
        date=df["_dt"].dt.strftime("%Y-%m-%d"),
    )
    df = df.dropna(subset=["home_goals", "away_goals"])  # type: ignore[arg-type]

    def _name(x):
        try:
            return id_to_name.get(int(x), str(x))
        except Exception:
            return str(x)

    df["home_team"] = df["home_id"].map(_name)
    df["away_team"] = df["away_id"].map(_name)

    def _row_outcome(r) -> str:
        try:
            if r["home_goals"] > r["away_goals"]:
                return "home_win"
            if r["home_goals"] < r["away_goals"]:
                return "away_win"
            return "draw"
        except Exception:
            return "draw"

    df["outcome"] = df.apply(_row_outcome, axis=1)
    df["season_id"] = season
    out = df[["season_id", "date", "home_team", "away_team", "home_goals", "away_goals", "outcome"]].copy()
    out = out.reset_index(drop=True)
    logger.info(
        "load_allsvenskan_api_df(): season=%s rows=%d",
        season,
        len(out),
    )
    return out


def load_allsvenskan_api_df_many(
    seasons: Iterable[int], *, force_refresh: bool = False, save_path: Optional[str | Path] = None
) -> pd.DataFrame:
    seasons = list(seasons)
    frames = [load_allsvenskan_api_df(s, force_refresh=force_refresh) for s in seasons]
    if not frames:
        return pd.DataFrame(columns=["season_id", "date", "home_team", "away_team", "home_goals", "away_goals", "outcome"])
    merged = pd.concat(frames, ignore_index=True)
    with pd.option_context("mode.chained_assignment", None):
        try:
            merged["_dt"] = pd.to_datetime(merged["date"], errors="coerce")
            merged = merged.sort_values(["season_id", "_dt"]).drop(columns=["_dt"])  # type: ignore[arg-type]
        except Exception:
            pass
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(save_path, index=False)
        logger.info("Persisted merged Allsvenskan CSV to %s", save_path)
    logger.info(
        "load_allsvenskan_api_df_many(): seasons=%s rows=%d",
        ",".join(map(str, seasons)),
        len(merged),
    )
    return merged

__all__ = [
    "DATA_DIR",
    "SHL_DIR",
    "fetch_shl_json",
    "load_shl_df",
    "load_shl_df_many",
    "fetch_shl_eliteprospects",
    "load_shl_df_eliteprospects",
    "fetch_shl_sportradar_schedule",
    "load_shl_df_sportradar",
    # Allsvenskan official API helpers (fixtures/results)
    "load_allsvenskan_api_df",
    "load_allsvenskan_api_df_many",
]
