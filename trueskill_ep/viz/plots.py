from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt

from ..core.ratings import Rating
import numpy as np


def plot_rating_trajectories(player_history: Dict[str, List[Tuple[int, Rating]]]):
    """Plot rating trajectories for a set of players.

    Parameters
    ----------
    player_history : dict
        Mapping from player IDs to lists of (match_index, Rating) pairs.
        Each list should be sorted by match_index. The match_index can
        correspond to chronological order or simply the number of matches
        played.

    """
    plt.figure(figsize=(8, 4))
    for player, trajectory in player_history.items():
        xs = [i for i, _ in trajectory]
        mus = [r.mu for _, r in trajectory]
        sigmas = [r.sigma for _, r in trajectory]
        plt.plot(xs, mus, label=player)
        # Plot ±2σ bands as a shaded area
        upper = [m + 2 * s for m, s in zip(mus, sigmas)]
        lower = [m - 2 * s for m, s in zip(mus, sigmas)]
        plt.fill_between(xs, lower, upper, alpha=0.1)
    plt.xlabel("Match index")
    plt.ylabel("Skill mean (μ)")
    plt.title("Player rating trajectories")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_topn_by_season(per_season_ratings: Dict[str, Dict[str, Rating]], n: int = 10):
    """Plot top-N entities per season by posterior mean μ with error bars.

    Parameters
    ----------
    per_season_ratings : dict
        Mapping season_id -> { entity -> Rating }.
    n : int
        Number of top entities to plot per season.
    """
    seasons = sorted(per_season_ratings.keys())
    num_seasons = len(seasons)
    fig, axes = plt.subplots(1, num_seasons, figsize=(5 * num_seasons, 4), squeeze=False)
    for ax, season in zip(axes.flat, seasons):
        items = sorted(per_season_ratings[season].items(), key=lambda x: x[1].mu, reverse=True)[:n]
        labels = [k for k, _ in items]
        mus = [r.mu for _, r in items]
        sigmas = [r.sigma for _, r in items]
        y = list(range(len(items)))[::-1]
        ax.barh(y, mus, xerr=[2 * s for s in sigmas], alpha=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Skill μ (±2σ)")
        ax.set_title(f"Top {n} – {season}")
    plt.tight_layout()
    plt.show()


def plot_team_lines_by_date(
    history_by_team: Dict[str, List[Tuple[object, Rating]]],
    *,
    teams: Iterable[str] | None = None,
    with_band: bool = True,
):
    """Plot each team's rating mean over time (date on x-axis).

    Parameters
    ----------
    history_by_team : dict[str, list[tuple[date, Rating]]]
        Output from `rate_stream`, mapping team to a list of (date, Rating).
    teams : optional iterable of team ids to filter which lines to show.
    with_band : bool, default True
        If True, show ±2σ shaded confidence bands.
    """
    plt.figure(figsize=(10, 5))
    for team, traj in history_by_team.items():
        if teams is not None and team not in teams:
            continue
        # Sort by date if comparable
        try:
            traj = sorted(traj, key=lambda t: t[0])
        except Exception:
            pass
        dates = [t for t, _ in traj]
        mus = [r.mu for _, r in traj]
        sigmas = [r.sigma for _, r in traj]
        plt.plot(dates, mus, label=team)
        if with_band:
            upper = [m + 2 * s for m, s in zip(mus, sigmas)]
            lower = [m - 2 * s for m, s in zip(mus, sigmas)]
            plt.fill_between(dates, lower, upper, alpha=0.1)
    plt.xlabel("Date")
    plt.ylabel("Skill mean (μ)")
    plt.title("Team skill over time")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_beliefs_snapshot(ratings: Dict[str, Rating], teams: Iterable[str] | None = None, *, span: float = 3.0):
    """Plot Gaussian PDFs for selected teams on one axis.

    Parameters
    ----------
    ratings : dict[str, Rating]
        Mapping of team -> Rating at a snapshot in time.
    teams : optional iterable[str]
        Subset to plot; if None, plots all.
    span : float
        Number of standard deviations to each side for the x-range.
    """
    if teams is None:
        teams = ratings.keys()
    xs_all = []
    for t in teams:
        r = ratings[t]
        xs_all.append(r.mu - span * r.sigma)
        xs_all.append(r.mu + span * r.sigma)
    if not xs_all:
        return
    x_min, x_max = min(xs_all), max(xs_all)
    xs = np.linspace(x_min, x_max, 400)
    plt.figure(figsize=(8, 4))
    for t in teams:
        r = ratings[t]
        pdf = (1.0 / (r.sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xs - r.mu) / r.sigma) ** 2)
        plt.plot(xs, pdf, label=t)
    plt.title("Belief distributions (Gaussian PDFs)")
    plt.xlabel("Skill μ")
    plt.ylabel("Density")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.show()
