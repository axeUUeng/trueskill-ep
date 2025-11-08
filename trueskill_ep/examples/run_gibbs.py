from __future__ import annotations

"""Command-line demo for the Gibbs sampling helpers.

Run with:

    uv run python -m trueskill_ep.examples.run_gibbs --topn 5

The script processes a stream of matches (default: bundled
Allsvenskan sample), applies :func:`trueskill_ep.math.gibbs.get_posterior`
after every match, and prints the top-N teams by posterior mean.
"""

import argparse
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from trueskill_ep.io import datasets
from trueskill_ep.math.gibbs import get_posterior, prediction
from trueskill_ep.logging_utils import get_logger


logger = get_logger()


@dataclass
class SkillState:
    mu: float
    sigma2: float
    sample: float


def _load_matches(league: str, year_from: int, year_to: int, csv: str | None) -> pd.DataFrame:
    if league == "allsvenskan":
        return datasets.load_allsvenskan(year_from, year_to, path=csv)
    if league == "shl":
        return datasets.load_shl(year_from, year_to, path=csv)
    raise ValueError(f"Unsupported league: {league}")


def _iter_matches(df: pd.DataFrame) -> Iterable[Tuple[pd.Timestamp, str, str, str]]:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values(["season_id" if "season_id" in df.columns else "date", "date"])
    for _, row in df.iterrows():
        yield (row["date"], row["home_team"], row["away_team"], row["outcome"])


def _init_skills(teams: Iterable[str], mu0: float, sigma0: float, rng: np.random.Generator) -> Dict[str, SkillState]:
    sigma2 = sigma0 ** 2
    return {
        team: SkillState(mu=mu0, sigma2=sigma2, sample=float(rng.normal(mu0, sigma0)))
        for team in teams
    }


def run(args: argparse.Namespace) -> None:
    df = _load_matches(args.league, args.year_from, args.year_to, args.csv)
    matches = list(_iter_matches(df))
    if not matches:
        raise SystemExit("No matches found in the selected range")

    rng = np.random.default_rng(args.seed)
    teams = sorted(set(df["home_team"]).union(df["away_team"]))
    skills = _init_skills(teams, args.mu0, args.sigma0, rng)
    beta_var = args.beta ** 2 if args.beta_var is None else args.beta_var
    records: List[Dict[str, object]] = []
    draws_skipped = 0

    for idx, (date, home, away, outcome) in enumerate(matches, 1):
        outcome_lower = str(outcome).lower()
        if outcome_lower == "draw":
            draws_skipped += 1
            continue
        if outcome_lower not in {"home_win", "away_win", "win", "loss"}:
            raise ValueError(f"Unhandled outcome label: {outcome}")
        y = 1 if outcome_lower in {"home_win", "win"} else -1

        state_home = skills[home]
        state_away = skills[away]
        mu_vec = np.array([state_home.mu, state_away.mu])
        cov = np.diag([state_home.sigma2, state_away.sigma2])

        pred = prediction(mu_vec, cov, beta_var)
        posterior = get_posterior(
            initial_point=[state_home.sample, state_away.sample],
            num_samples=args.num_samples,
            outcome=y,
            performance_variance=beta_var,
            prior_mean=mu_vec,
            prior_cov=cov,
            rng=rng,
        )

        skills[home] = SkillState(
            mu=float(posterior.posterior_mean[0]),
            sigma2=float(posterior.posterior_cov[0, 0]),
            sample=float(posterior.last_sample[0]),
        )
        skills[away] = SkillState(
            mu=float(posterior.posterior_mean[1]),
            sigma2=float(posterior.posterior_cov[1, 1]),
            sample=float(posterior.last_sample[1]),
        )

        if args.history_csv:
            records.append(
                {
                    "date": date,
                    "home_team": home,
                    "away_team": away,
                    "outcome": outcome,
                    "prediction": pred.predicted,
                    "prob_home": pred.prob_team1,
                    "prob_away": pred.prob_team2,
                    "mu_home": skills[home].mu,
                    "sigma_home": math.sqrt(skills[home].sigma2),
                    "mu_away": skills[away].mu,
                    "sigma_away": math.sqrt(skills[away].sigma2),
                }
            )

        if idx % 50 == 0:
            logger.info(f"Processed {idx} matches")

    if args.history_csv and records:
        pd.DataFrame(records).to_csv(args.history_csv, index=False)
        logger.info(f"history written to {args.history_csv}")

    if draws_skipped:
        logger.info(
            f"Skipped {draws_skipped} draws (only binary outcomes supported)"
        )

    standings = [
        {
            "team": team,
            "mu": state.mu,
            "sigma": math.sqrt(state.sigma2),
            "conservative": state.mu - 3 * math.sqrt(state.sigma2),
        }
        for team, state in skills.items()
    ]
    standings.sort(key=lambda r: r["mu"], reverse=True)

    topn = standings[: args.topn]
    df_top = pd.DataFrame(topn)
    print(df_top.to_string(index=False, formatters={"mu": "{:.3f}".format, "sigma": "{:.3f}".format, "conservative": "{:.3f}".format}))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Gibbs sampler demo over a dataset")
    parser.add_argument("--league", choices=["allsvenskan", "shl"], default="allsvenskan")
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional path to a CSV with columns date,home_team,away_team,home_goals,away_goals",
    )
    parser.add_argument("--year-from", type=int, default=2023)
    parser.add_argument("--year-to", type=int, default=2024)
    parser.add_argument("--mu0", type=float, default=25.0)
    parser.add_argument("--sigma0", type=float, default=25.0 / 3.0)
    parser.add_argument("--beta", type=float, default=25.0 / 6.0, help="Performance std-dev β")
    parser.add_argument(
        "--beta-var",
        type=float,
        default=None,
        help="Performance variance β² (overrides --beta if provided)",
    )
    parser.add_argument("--num-samples", type=int, default=400)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--topn", type=int, default=10)
    parser.add_argument("--history-csv", type=str, default=None, help="Optional CSV path to store per-match history")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
