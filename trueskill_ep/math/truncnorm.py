

from __future__ import annotations

import math
from typing import Union

import numpy as np
from scipy.stats import norm


def _phi(z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Standard normal PDF."""
    return norm.pdf(z)


def _Phi(z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Standard normal CDF."""
    return norm.cdf(z)


def _logPhi(z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Natural logarithm of the standard normal CDF.

    Using the log-CDF helps avoid underflow when z is large negative.
    """
    return norm.logcdf(z)


def V(z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Compute V(z) = φ(z) / Φ(z).

    This function arises when computing the mean of a truncated
    normal distribution. It is well-defined for real z; however, when z
    is very negative, Φ(z) can underflow to zero. In such cases we use
    an approximation based on the log-CDF.
    """
    z = np.asarray(z)
    # Where Φ(z) is extremely small, fall back to log-space evaluation
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
        phi = _phi(z)
        Phi = _Phi(z)
        # Mask where Phi is tiny
        mask = Phi < 1e-10
        V = np.zeros_like(z, dtype=float)
        V[~mask] = phi[~mask] / Phi[~mask]
        if np.any(mask):
            # For extreme negative z, use -z to approximate φ(z)/Φ(z)
            # following log-exp trick: φ(z)/Φ(z) ≈ |z| when z<<0
            # derive from asymptotic expansion of tail probability
            V[mask] = np.abs(z[mask])
    return V


def W(z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Compute W(z) = V(z) * [V(z) + z].

    This term appears in the variance update of a truncated normal. As
    with :func:`V`, we handle extreme values to maintain numerical
    stability.
    """
    z = np.asarray(z)
    v = V(z)
    return v * (v + z)


def draw_margin(beta: float, draw_probability: float) -> float:
    """Compute the performance difference margin that results in a given draw probability.

    In the TrueSkill model, the difference in team performances `d` is
    normally distributed with zero mean and variance `2*beta**2` (for
    two players of equal skill). The probability of a draw is then
    `P(|d| ≤ m)`, where `m` is the draw margin. This function solves
    for `m` such that the draw probability equals `draw_probability`.

    Parameters
    ----------
    beta : float
        The performance standard deviation (β) parameter.
    draw_probability : float
        Desired probability of a draw in the TrueSkill model.

    Returns
    -------
    float
        The margin `m` such that `P(|d| ≤ m) = draw_probability`.
    """
    if not 0 < draw_probability < 1:
        raise ValueError("draw_probability must be in (0, 1)")
    # Solve Φ(m / (√2 * β)) - Φ( -m / (√2 * β)) = draw_probability
    # By symmetry, this simplifies to 2Φ(z) - 1 = draw_prob, z = m/(√2 β)
    z = norm.ppf((draw_probability + 1.0) / 2.0)
    return z * math.sqrt(2.0) * beta