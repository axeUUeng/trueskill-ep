from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt

from ..core.ratings import Rating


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