from __future__ import annotations

"""Run a TrueSkill-EP simulation over Allsvenskan/SHL data and plot results.

Usage examples:
  - CSV samples (default):
      python -m trueskill_ep.examples.run_first_simulation

  - API (Allsvenskan seasons 2023,2024):
      python -m trueskill_ep.examples.run_first_simulation --source api --league allsvenskan --seasons 2023,2024

  - API (SHL season 2023-2024):
      python -m trueskill_ep.examples.run_first_simulation --source api --league shl --seasons 2023-2024
"""

from typing import Iterable, Tuple
from pathlib import Path
import argparse
import pandas as pd

from trueskill_ep.core.ratings import rate_season, rate_stream
from trueskill_ep.io import datasets
from trueskill_ep.viz import graphviz as viz_graph
from trueskill_ep.viz import plots as viz_plots
from trueskill_ep.viz.plots import plot_topn_by_season, plot_team_lines_by_date
from trueskill_ep.logging_utils import get_logger, setup_logging

logger = get_logger()

def _load_df(
    league: str,
    source: str,
    seasons_arg: str | None,
    *,
    force_refresh: bool = False,
    save_merged_csv: str | None = None,
) -> pd.DataFrame:
    
    if source == "csv":
        if league == "allsvenskan":
            # Use bundled sample year range
            df = datasets.load_allsvenskan(2023, 2024)
            logger.info(
                "Loaded CSV dataset for Allsvenskan seasons 2023-2024 (%d rows)",
                len(df),
            )
            return df
        elif league == "shl":
            df = datasets.load_shl(2023, 2024)
            logger.info(
                "Loaded CSV dataset for SHL seasons 2023-2024 (%d rows)",
                len(df),
            )
            return df
        else:
            raise ValueError("league must be 'allsvenskan' or 'shl'")

    # API path (requires requests + network access)
    from trueskill_ep.io import api_client

    if league == "allsvenskan":
        if seasons_arg:
            seasons = [int(s) for s in seasons_arg.split(",") if s]
        else:
            seasons = [2023, 2024]
        # Always use the Allsvenskan official API for Allsvenskan
        df = api_client.load_allsvenskan_api_df_many(
            seasons,
            force_refresh=force_refresh,
            save_path=save_merged_csv,
        )
        logger.info(
            "Loaded Allsvenskan API seasons=%s rows=%d",
            ",".join(map(str, seasons)),
            len(df),
        )
        return df
    elif league == "shl":
        if seasons_arg:
            seasons = [s for s in seasons_arg.split(",") if s]
        else:
            seasons = ["2023-2024"]
        df = api_client.load_shl_df_many(seasons, force_refresh=force_refresh)
        logger.info(
            "Loaded SHL API seasons=%s rows=%d",
            ",".join(map(str, seasons)),
            len(df),
        )
        return df
    else:
        raise ValueError("league must be 'allsvenskan' or 'shl'")


def _to_outcome(s: str) -> str:
    return {"home_win": "win", "away_win": "loss", "draw": "draw"}[s]


def _iter_per_season(df: pd.DataFrame) -> Iterable[Tuple[str, str, str, str]]:
    for _, r in df.iterrows():
        yield (str(r.season_id), r.home_team, r.away_team, _to_outcome(r.outcome))


def _iter_stream(df: pd.DataFrame) -> Iterable[Tuple[pd.Timestamp, str, str, str]]:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for _, r in df.sort_values(["season_id", "date"]).iterrows():
        yield (r.date, r.home_team, r.away_team, _to_outcome(r.outcome))


def main():
    parser = argparse.ArgumentParser(description="Run TrueSkill-EP example simulation")
    parser.add_argument("--league", choices=["allsvenskan", "shl"], default="allsvenskan")
    parser.add_argument("--source", choices=["csv", "api"], default="csv")
    parser.add_argument("--seasons", type=str, default=None, help="Comma-separated seasons (CSV: ignored). For Allsvenskan use years like 2023,2024. For SHL use strings like 2023-2024.")
    parser.add_argument("--topn", type=int, default=5)
    parser.add_argument("--force-refresh", action="store_true", help="Force re-fetching remote data (API mode)")
    parser.add_argument("--no-stream-lineplot", action="store_true", help="Disable time-series line plot")
    parser.add_argument(
        "--save-csv-dir",
        type=str,
        default=None,
        help="If set in API mode, saves per-season CSVs to this directory (e.g., data/allsvenskan_api/seasons)",
    )
    parser.add_argument(
        "--save-merged-csv",
        type=str,
        default=None,
        help="If set in API mode, saves merged CSV for all requested seasons to this path",
    )
    parser.add_argument(
        "--no-stats",
        action="store_true",
        help="Disable printing standings and summary tables",
    )
    parser.add_argument(
        "--render-graph",
        action="store_true",
        help="Render a factor graph for the first completed match",
    )
    parser.add_argument(
        "--graph-out",
        type=str,
        default="data/factor_graphs/first_match",
        help="Output path (without extension) for rendered graph (SVG/DOT)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level for diagnostics from the ratings engine",
    )
    args = parser.parse_args()

    # Configure logging if requested
    if args.log_level:
        setup_logging(args.log_level)
        logger.info("Log level overridden via CLI: %s", args.log_level)

    df = _load_df(
        args.league,
        args.source,
        args.seasons,
        force_refresh=args.force_refresh,
        save_merged_csv=(args.save_merged_csv if args.source == "api" else None),
    )

    # Optionally save per-season CSVs when using API source
    if args.source == "api" and args.save_csv_dir:
        out_dir = Path(args.save_csv_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for season_id, part in df.groupby("season_id"):
            out_path = out_dir / f"{args.league}_{season_id}.csv"
            part.sort_values(["season_id", "date"]).to_csv(out_path, index=False)
            logger.info("Saved per-season CSV: %s", str(out_path))
    # Basic dataset summary
    try:
        n_matches = len(df)
        seasons = sorted(set(df["season_id"]))
        teams = set(df["home_team"]).union(set(df["away_team"]))
        df_dates = pd.to_datetime(df["date"], errors="coerce")
        first_date = str(df_dates.min().date()) if not df_dates.isna().all() else "?"
        last_date = str(df_dates.max().date()) if not df_dates.isna().all() else "?"
        logger.info(
            "dataset: matches=%d seasons=%s teams=%d date_range=%s..%s",
            n_matches,
            ",".join(map(str, seasons)),
            len(teams),
            first_date,
            last_date,
        )
    except Exception:
        pass

    # Top-N bar chart per season (final standings)
    logger.info("Starting per-season rating pass with ep_passes=1")
    per_season = rate_season(_iter_per_season(df), ep_passes=1)
    viz_plots.plot_topn_by_season(per_season, n=args.topn)

    # Optional statistics tables (standings + uncertainty)
    if not args.no_stats:
        try:
            from tabulate import tabulate  # type: ignore
        except Exception:
            tabulate = None  # type: ignore

        for season_id in sorted(per_season.keys()):
            items = sorted(per_season[season_id].items(), key=lambda kv: kv[1].mu, reverse=True)
            season_df = df[df["season_id"] == (int(season_id) if str(season_id).isdigit() else season_id)]
            mp = (
                season_df.groupby("home_team").size().add(season_df.groupby("away_team").size(), fill_value=0).astype(int)
            )
            rows = [
                {
                    "#": i + 1,
                    "Team": team,
                    "matches": int(mp.get(team, 0)),
                    "mu": f"{r.mu:.2f}",
                    "sigma": f"{r.sigma:.2f}",
                    "conservative (mu-3*sigma)": f"{(r.mu - 3*r.sigma):.2f}",
                }
                for i, (team, r) in enumerate(items)
            ]
            headers = list(rows[0].keys()) if rows else ["#", "Team", "matches", "mu", "sigma", "conservative (mu-3*sigma)"]
            print(f"\nStandings – {season_id}")
            if tabulate is not None and rows:
                print(tabulate([list(r.values()) for r in rows], headers=headers, tablefmt="github"))
            else:
                # Fallback simple formatting
                print(pd.DataFrame(rows).to_string(index=False))

            # Uncertainty table (top 5 by sigma)
            uncertain = sorted(items, key=lambda kv: kv[1].sigma, reverse=True)[:5]
            urows = [
                {"#": i + 1, "Team": team, "sigma": f"{r.sigma:.2f}", "mu": f"{r.mu:.2f}"}
                for i, (team, r) in enumerate(uncertain)
            ]
            if urows:
                print(f"\nHighest Uncertainty – {season_id}")
                if tabulate is not None:
                    print(tabulate([list(r.values()) for r in urows], headers=list(urows[0].keys()), tablefmt="github"))
                else:
                    print(pd.DataFrame(urows).to_string(index=False))

    # Optional line plot over time using streaming ratings
    if not args.no_stream_lineplot:
        history = rate_stream(_iter_stream(df))
        viz_plots.plot_team_lines_by_date(history)

        # Show belief distributions snapshot for top-N from latest season
        try:
            last_season = sorted(per_season.keys())[-1]
            last_ratings = per_season[last_season]
            topn = [t for t, _ in sorted(last_ratings.items(), key=lambda kv: kv[1].mu, reverse=True)[: args.topn]]
            viz_plots.plot_beliefs_snapshot(last_ratings, teams=topn)
        except Exception:
            pass

    # Optional: render a factor graph for the first completed match
    if args.render_graph:
        try:
            df_completed = df.dropna(subset=["home_goals", "away_goals"])  # type: ignore[arg-type]
            if len(df_completed) > 0:
                first = df_completed.sort_values(["season_id", "date"]).iloc[0]
                team_a = [str(first.home_team)]
                team_b = [str(first.away_team)]
                g = viz_graph.match_factor_graph(team_a, team_b)
                out_path = viz_graph.render_graph(g, args.graph_out, format="svg")
                logger.info("Factor graph written to: %s", out_path)
        except Exception as e:
            logger.warning("Graph rendering failed: %s", e)


if __name__ == "__main__":
    main()
