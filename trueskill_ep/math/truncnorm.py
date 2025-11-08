from __future__ import annotations

from math import log, pi
from typing import Union

import numpy as np
from scipy.special import ndtr, log_ndtr, ndtri

from trueskill_ep.logging_utils import get_logger

logger = get_logger()

LOG2PI = log(2.0 * pi)


def phi(z: Union[float, np.ndarray]) -> np.ndarray:
    """Standard normal PDF evaluated at ``z``.

    Accepts scalars or numpy arrays and returns a numpy array.
    """
    z_arr = np.asarray(z, dtype=float)
    return np.exp(-0.5 * z_arr * z_arr - 0.5 * LOG2PI)


def Phi(z: Union[float, np.ndarray]) -> np.ndarray:
    """Standard normal CDF evaluated at ``z`` (uses ``scipy.special.ndtr``)."""
    return ndtr(np.asarray(z, dtype=float))


def V_win(z: Union[float, np.ndarray]) -> np.ndarray:
    """One-sided V for lower truncation (win): X > m.

    For standardized ``z = (mu - m) / sigma``:
    V_win(z) = φ(z) / (1 - Φ(z)). Uses a stable log-space denominator.
    """
    z_arr = np.asarray(z, dtype=float)
    log_num = -0.5 * z_arr * z_arr - 0.5 * LOG2PI
    log_den = log_ndtr(-z_arr)  # log(1 - Phi(z)) == log Phi(-z)
    return np.exp(log_num - log_den)


def W_win(z: Union[float, np.ndarray]) -> np.ndarray:
    """One-sided W for lower truncation (win): W = V * (V + z)."""
    v = V_win(z)
    return v * (v + np.asarray(z, dtype=float))


def V_loss(z: Union[float, np.ndarray]) -> np.ndarray:
    """One-sided V for upper truncation (loss): X < m via symmetry."""
    return -V_win(-np.asarray(z, dtype=float))


def W_loss(z: Union[float, np.ndarray]) -> np.ndarray:
    """One-sided W for upper truncation (loss) via symmetry."""
    return W_win(-np.asarray(z, dtype=float))


def V(z: Union[float, np.ndarray], side: str = "upper") -> np.ndarray:
    """One-sided V helper.

    Parameters
    ----------
    z : array-like
        Standardized margin (mu - m)/sigma.
    side : {'upper', 'lower'}
        'upper' corresponds to X > m (win), 'lower' to X < m (loss).
    """
    if side == "upper":
        return V_win(z)
    if side == "lower":
        return V_loss(z)
    logger.info(f"V(): invalid side={side}")
    raise ValueError("side must be 'upper' or 'lower'")


def W(z: Union[float, np.ndarray], side: str = "upper") -> np.ndarray:
    """One-sided W helper. See :func:`V` for parameterization."""
    if side == "upper":
        return W_win(z)
    if side == "lower":
        return W_loss(z)
    logger.info(f"W(): invalid side={side}")
    raise ValueError("side must be 'upper' or 'lower'")


def _interval_Z(z_a: np.ndarray, z_b: np.ndarray) -> np.ndarray:
    """Compute Z = Φ(z_b) - Φ(z_a) with a simple tail-safe path."""
    zb = np.asarray(z_b, dtype=float)
    za = np.asarray(z_a, dtype=float)
    Z = ndtr(zb) - ndtr(za)
    tiny = 1e-300
    # Fallback to log-space if underflow or non-positive due to cancellation
    mask = (Z <= tiny) | ~np.isfinite(Z)
    if np.any(mask):
        logger.info(
            f"_interval_Z: using log-space fallback for {int(np.sum(mask))} entries"
        )
        Z_alt = np.exp(log_ndtr(zb[mask])) - np.exp(log_ndtr(za[mask]))
        Z = np.where(mask, Z_alt, Z)
    return Z


def V_interval(z_a: Union[float, np.ndarray], z_b: Union[float, np.ndarray]) -> np.ndarray:
    """Two-sided V for interval truncation a ≤ X ≤ b.

    Parameters use standardized bounds: z_a = (a - mu)/sigma,
    z_b = (b - mu)/sigma.
    """
    za = np.asarray(z_a, dtype=float)
    zb = np.asarray(z_b, dtype=float)
    Z = _interval_Z(za, zb)
    if np.any(Z <= 0):
        logger.info("V_interval(): non-positive Z detected")
        raise ValueError("Interval probability Z is non-positive; invalid bounds or severe underflow")
    num = phi(za) - phi(zb)
    return num / Z


def W_interval(z_a: Union[float, np.ndarray], z_b: Union[float, np.ndarray]) -> np.ndarray:
    """Two-sided W for interval truncation a ≤ X ≤ b."""
    za = np.asarray(z_a, dtype=float)
    zb = np.asarray(z_b, dtype=float)
    Z = _interval_Z(za, zb)
    if np.any(Z <= 0):
        logger.info("W_interval(): non-positive Z detected")
        raise ValueError("Interval probability Z is non-positive; invalid bounds or severe underflow")
    v = V_interval(za, zb)
    term = (za * phi(za) - zb * phi(zb)) / Z
    return v * v + term


def draw_margin(beta: float, draw_probability: float) -> float:
    """Draw margin m for target draw probability in 1v1 TrueSkill.

    The performance difference D ~ N(0, 2β²). For target draw
    probability p, the margin is m = √2 · β · Φ⁻¹((p + 1)/2).

    Parameters
    ----------
    beta : float
        Performance standard deviation (β). Must be > 0.
    draw_probability : float
        Target draw probability p in (0, 1).
    """
    if not (0.0 < draw_probability < 1.0):
        logger.info(f"draw_margin(): invalid draw_probability={draw_probability:.3f}")
        raise ValueError("draw_probability must be in (0, 1)")
    if beta <= 0:
        logger.info(f"draw_margin(): invalid beta={beta:.3f}")
        raise ValueError("beta must be > 0")
    margin = (2.0 ** 0.5) * beta * ndtri((draw_probability + 1.0) / 2.0)
    logger.info(
        f"draw_margin(): beta={beta:.3f} draw_probability={draw_probability:.3f} "
        f"margin={margin:.6f}"
    )
    return margin
