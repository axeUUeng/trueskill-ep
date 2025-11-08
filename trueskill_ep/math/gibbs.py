"""Gibbs sampling helpers for two-team TrueSkill updates.

This module implements two small utilities inspired by an experimental
approach the user shared:

* :func:`prediction` evaluates which team is more likely to win given
  their current skill posterior (mean vector ``mu_s`` and covariance
  ``sigma_s``) and an observation noise variance ``performance_variance``
  (β²).
* :func:`get_posterior` runs a lightweight Gibbs sampler for the latent
  skills of two teams conditioned on a binary outcome ``y ∈ {+1, -1}``
  and returns the posterior mean/covariance together with the generated
  samples.

Both helpers operate in the two-team (1‑vs‑1) setting and are intended
for experimentation rather than as part of the main EP schedule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from trueskill_ep.logging_utils import get_logger

logger = get_logger()

_A = np.array([[1.0, -1.0]])


@dataclass(frozen=True)
class PredictionResult:
    """Container with win probabilities and the argmax prediction."""

    prob_team1: float
    prob_team2: float
    predicted: int


@dataclass(frozen=True)
class GibbsPosterior:
    """Summary of the Gibbs sampler state for two skills."""

    posterior_mean: NDArray[np.float64]
    posterior_cov: NDArray[np.float64]
    last_sample: NDArray[np.float64]
    samples: NDArray[np.float64]


def _validate_inputs(mu_s: ArrayLike, sigma_s: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    mu = np.asarray(mu_s, dtype=float).reshape(-1)
    if mu.size != 2:
        raise ValueError("mu_s must describe exactly two skills")
    sigma = np.asarray(sigma_s, dtype=float)
    if sigma.shape != (2, 2):
        raise ValueError("sigma_s must be a 2x2 covariance matrix")
    if not np.allclose(sigma, sigma.T, atol=1e-10):
        raise ValueError("sigma_s must be symmetric")
    try:
        np.linalg.cholesky(sigma)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - defensive path
        raise ValueError("sigma_s must be positive definite") from exc
    return mu, sigma


def prediction(mu_s: ArrayLike, sigma_s: ArrayLike, performance_variance: float) -> PredictionResult:
    """Predict the winner between two teams based on their skill Gaussians.

    Parameters
    ----------
    mu_s : array-like of shape (2,)
        Mean vector ``[mu_team1, mu_team2]``.
    sigma_s : array-like of shape (2, 2)
        Covariance matrix of the skills. Off-diagonal entries can encode
        correlation between the two skill variables.
    performance_variance : float
        Observation noise variance β² relating skills to performance.

    Returns
    -------
    PredictionResult
        Contains the win probabilities for team 1/2 and the predicted
        winner (+1 for team 1, -1 for team 2).
    """

    if performance_variance <= 0:
        raise ValueError("performance_variance must be positive")
    mu, sigma = _validate_inputs(mu_s, sigma_s)
    mu_diff = float((_A @ mu.reshape(2, 1))[0, 0])
    sigma_diff = float(performance_variance + (_A @ sigma @ _A.T)[0, 0])
    if sigma_diff <= 0:
        raise ValueError("Resulting performance variance must be positive")

    std = float(sigma_diff ** 0.5)
    prob_team2 = float(stats.norm.cdf(0.0, loc=mu_diff, scale=std))
    prob_team1 = 1.0 - prob_team2
    predicted = 1 if prob_team1 >= prob_team2 else -1
    return PredictionResult(prob_team1=prob_team1, prob_team2=prob_team2, predicted=predicted)


def get_posterior(
    initial_point: ArrayLike,
    num_samples: int,
    outcome: int,
    performance_variance: float,
    prior_mean: ArrayLike,
    prior_cov: ArrayLike,
    *,
    rng: np.random.Generator | None = None,
) -> GibbsPosterior:
    """Run a simple Gibbs sampler for two latent skills given an outcome.

    Parameters
    ----------
    initial_point : array-like of shape (2,)
        Starting point for the Markov chain (typically the previous
        skills sampled for the two teams).
    num_samples : int
        Number of Gibbs iterations to perform.
    outcome : int
        Encoded match result where ``+1`` means team 1 wins and ``-1``
        means team 2 wins.
    performance_variance : float
        Observation noise variance β² for the performance difference.
    prior_mean : array-like of shape (2,) or (2, 1)
        Mean vector of the prior belief on the two skills.
    prior_cov : array-like of shape (2, 2)
        Covariance matrix of the prior belief.
    rng : numpy.random.Generator, optional
        Random generator to make sampling reproducible.

    Returns
    -------
    GibbsPosterior
        Posterior summary together with all sampled points (the first row
        equals ``initial_point``).
    """

    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if performance_variance <= 0:
        raise ValueError("performance_variance must be positive")
    if outcome not in (-1, 1):
        raise ValueError("outcome must be +1 or -1")

    if rng is None:
        rng = np.random.default_rng()

    start = np.asarray(initial_point, dtype=float).reshape(-1)
    if start.size != 2:
        raise ValueError("initial_point must contain two entries")

    mu_prior, cov_prior = _validate_inputs(prior_mean, prior_cov)
    mu_prior = mu_prior.reshape(2, 1)

    samples = np.empty((num_samples + 1, 2), dtype=float)
    samples[0] = start

    beta_std = float(performance_variance ** 0.5)
    beta_precision = 1.0 / performance_variance
    sigma_inv = np.linalg.inv(cov_prior)
    precision = sigma_inv + beta_precision * (_A.T @ _A)
    S = np.linalg.inv(precision)
    prior_term = sigma_inv @ mu_prior

    last_sample = start
    m = mu_prior
    for i in range(num_samples):
        s1, s2 = samples[i]
        loc = s1 - s2
        if outcome == 1:
            low, high = 0.0, np.inf
        else:
            low, high = -np.inf, 0.0
        a = (low - loc) / beta_std
        b = (high - loc) / beta_std
        t = float(stats.truncnorm.rvs(a, b, loc=loc, scale=beta_std, random_state=rng))

        m = S @ (prior_term + beta_precision * (_A.T * t))
        last_sample = rng.multivariate_normal(mean=m.ravel(), cov=S)
        samples[i + 1] = last_sample

    logger.debug(
        "Gibbs posterior: outcome=%s mean=(%.3f, %.3f) sigma_diag=(%.3f, %.3f)",
        outcome,
        m[0, 0],
        m[1, 0],
        S[0, 0],
        S[1, 1],
    )

    return GibbsPosterior(
        posterior_mean=m.reshape(-1),
        posterior_cov=S,
        last_sample=last_sample,
        samples=samples,
    )


__all__ = ["PredictionResult", "GibbsPosterior", "prediction", "get_posterior"]
