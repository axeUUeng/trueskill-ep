"""Factor definitions for the TrueSkill EP factor graph.

This module defines small helper functions that implement the message
updates for each factor type in the TrueSkill factor graph. Each factor
relates one or more variables (represented as Gaussians) and defines
how messages are passed during the forward and backward passes.

The implementation here intentionally exposes a functional API rather
than a class hierarchy: each factor update is implemented as a pure
function of incoming messages. This makes the EP schedule in
``schedule.py`` easier to reason about and test.

The TrueSkill model consists of the following factors:

* **Prior** factor: encodes the prior belief on the latent skill of a
  player.
* **Performance** factor: relates a player's performance to their
  underlying skill via a Gaussian with variance β².
* **Team sum** factor: sums the performances of team members to form
  a team performance.
* **Difference** factor: computes the difference between two team
  performances.
* **Outcome** factor: truncates the performance difference depending on
  whether the outcome was a win, loss or draw.

Only a subset of these updates are implemented here; the remaining
functionality can be built incrementally.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from ..math.gaussian import Gaussian
from ..math.truncnorm import V, W


def prior_message(mu0: float, sigma0: float) -> Gaussian:
    """Return the prior belief on a player's skill.

    Parameters
    ----------
    mu0 : float
        Prior mean of the skill.
    sigma0 : float
        Prior standard deviation of the skill.

    Returns
    -------
    Gaussian
        A Gaussian representing the prior on the skill.
    """
    return Gaussian(mu=mu0, sigma2=sigma0 ** 2)


def performance_message(skill: Gaussian, beta: float) -> Gaussian:
    """Given a skill belief, compute the performance belief.

    In the TrueSkill model, the performance p is drawn from
    N(s, β²). This corresponds to convolving the skill Gaussian with a
    normal distribution of variance β².

    Parameters
    ----------
    skill : Gaussian
        Current belief about the player's skill.
    beta : float
        Performance standard deviation.

    Returns
    -------
    Gaussian
        The belief about the player's performance.
    """
    # Convolution of two Gaussians: μ_p = μ_s, σ²_p = σ²_s + β²
    return Gaussian(skill.mu, skill.sigma2 + beta ** 2)


def outcome_message(diff: Gaussian, outcome: str, draw_margin: float) -> Tuple[Gaussian, Gaussian]:
    """Update the difference belief given the match outcome.

    When two teams compete, the difference in their performances `d` is
    Gaussian. The outcome factor truncates this Gaussian depending on
    whether the result is a win, loss or draw. See [Herbrich et al., 2006].

    Parameters
    ----------
    diff : Gaussian
        Belief about the difference in team performances.
    outcome : {'win', 'loss', 'draw'}
        Outcome from the perspective of team A: 'win' if team A wins,
        'loss' if team A loses, and 'draw' for a draw.
    draw_margin : float
        The absolute margin below which results are considered a draw.

    Returns
    -------
    Tuple[Gaussian, Gaussian]
        A tuple `(new_diff, msg)` where `new_diff` is the updated
        marginal on the performance difference and `msg` is the
        outgoing message from the outcome factor to the difference node.
    """
    mu = diff.mu
    sigma = diff.sigma
    if outcome == "draw":
        # Compute updates for two-sided truncation: |d| <= m
        # Decompose into lower and upper truncation; use symmetry
        v = V(-draw_margin - mu) - V(draw_margin - mu)
        w = W(-draw_margin - mu) + W(draw_margin - mu)
        # Adjust mean and precision
        mu_new = mu + sigma * v
        sigma2_new = sigma ** 2 * (1 - w)
    elif outcome == "win":
        # Truncate below at margin m: d > m
        v = V((mu - draw_margin) / sigma)
        w = W((mu - draw_margin) / sigma)
        mu_new = mu + sigma * v
        sigma2_new = sigma ** 2 * (1 - w)
    elif outcome == "loss":
        # Truncate above at -margin: d < -m → same as reverse win
        v = -V((-mu - draw_margin) / sigma)
        w = W((-mu - draw_margin) / sigma)
        mu_new = mu + sigma * v
        sigma2_new = sigma ** 2 * (1 - w)
    else:
        raise ValueError("Invalid outcome; must be 'win', 'loss' or 'draw'")

    # Ensure variance stays positive and not too small
    sigma2_new = max(sigma2_new, 1e-12)
    new_diff = Gaussian(mu_new, sigma2_new)
    # For EP the outgoing message is computed by dividing the new marginal
    # by the incoming marginal. Here we return both for later combination.
    return new_diff, new_diff / diff