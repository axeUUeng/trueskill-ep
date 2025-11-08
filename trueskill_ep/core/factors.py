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

from typing import Iterable, List, Tuple

from ..math.gaussian import Gaussian
from ..math.truncnorm import V, W, V_interval, W_interval
from ..logging_utils import get_logger

logger = get_logger()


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
    result = Gaussian(mu=mu0, sigma2=sigma0 ** 2)
    logger.info(
        "prior_message(): mu0=%.3f sigma0=%.3f -> mu=%.3f sigma2=%.6f",
        mu0,
        sigma0,
        result.mu,
        result.sigma2,
    )
    return result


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
    result = Gaussian(skill.mu, skill.sigma2 + beta ** 2)
    logger.info(
        "performance_message(): skill=%s beta=%.3f -> sigma2=%.6f",
        skill,
        beta,
        result.sigma2,
    )
    return result


def team_sum_forward(performers: Iterable[Gaussian]) -> Gaussian:
    """Combine individual performance Gaussians into a team total.

    Returns a Gaussian with mean equal to the sum of means and variance
    equal to the sum of variances (independent assumption).
    """
    mus = 0.0
    var = 0.0
    performers = list(performers)
    for p in performers:
        mus += p.mu
        var += p.sigma2
    result = Gaussian(mus, var)
    logger.info(
        "team_sum_forward(): count=%d -> mu=%.3f sigma2=%.6f",
        len(performers),
        result.mu,
        result.sigma2,
    )
    return result


def team_sum_backward(team_total: Gaussian, performers: List[Gaussian]) -> List[Gaussian]:
    """Compute updated performer marginals from a team total.

    Given `team_total` as the updated marginal for the sum and current
    performer marginals, return new performer marginals by removing the
    contributions of others (Gaussian division in canonical space).
    """
    # Message to performer i is team_total divided by the sum of others
    updated: List[Gaussian] = []
    for i in range(len(performers)):
        others = [performers[j] for j in range(len(performers)) if j != i]
        if others:
            sum_others = team_sum_forward(others)
            msg_i = team_total / sum_others
        else:
            msg_i = team_total
        updated.append(msg_i)
        logger.info(
            "team_sum_backward(): performer=%d/%d -> %s",
            i + 1,
            len(performers),
            msg_i,
        )
    return updated


def diff_forward(team_a: Gaussian, team_b: Gaussian) -> Gaussian:
    """Form the performance difference d = t_A - t_B as a Gaussian."""
    mu = team_a.mu - team_b.mu
    sigma2 = team_a.sigma2 + team_b.sigma2
    result = Gaussian(mu, sigma2)
    logger.info("diff_forward(): team_a=%s team_b=%s -> %s", team_a, team_b, result)
    return result


def diff_backward(diff_new: Gaussian, team_a: Gaussian, team_b: Gaussian) -> Tuple[Gaussian, Gaussian]:
    """Propagate updated difference marginal back to team totals.

    Returns updated marginals for team A and B by holding one fixed and
    dividing out the other.
    """
    msg_to_a = diff_new / Gaussian(-team_b.mu, team_b.sigma2)  # treat -t_B
    msg_to_b = diff_new / Gaussian(team_a.mu, team_a.sigma2)
    logger.info("diff_backward(): diff=%s -> msg_to_a=%s msg_to_b=%s", diff_new, msg_to_a, msg_to_b)
    # The above uses a simplification; callers can further combine with priors
    return msg_to_a, msg_to_b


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
        # Two-sided truncation: -m <= d <= m
        za = (-draw_margin - mu) / sigma
        zb = (draw_margin - mu) / sigma
        v = V_interval(za, zb)
        w = W_interval(za, zb)
        mu_new = mu + sigma * v
        sigma2_new = sigma ** 2 * (1 - w)
    elif outcome == "win":
        # One-sided lower truncation: d > m
        z = (mu - draw_margin) / sigma
        v = V(z)
        w = W(z)
        mu_new = mu + sigma * v
        sigma2_new = sigma ** 2 * (1 - w)
    elif outcome == "loss":
        # One-sided upper truncation: d < -m
        z = (-mu - draw_margin) / sigma
        v = -V(z)
        w = W(z)
        mu_new = mu + sigma * v
        sigma2_new = sigma ** 2 * (1 - w)
    else:
        raise ValueError("Invalid outcome; must be 'win', 'loss' or 'draw'")

    # Ensure variance stays positive and not too small
    sigma2_new = max(sigma2_new, 1e-12)
    new_diff = Gaussian(mu_new, sigma2_new)
    logger.info(
        "outcome_message(): outcome=%s draw_margin=%.3f -> mu=%.3f sigma2=%.6f",
        outcome,
        draw_margin,
        mu_new,
        sigma2_new,
    )
    # For EP the outgoing message is computed by dividing the new marginal
    # by the incoming marginal. Here we return both for later combination.
    return new_diff, new_diff / diff
