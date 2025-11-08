from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from trueskill_ep.logging_utils import get_logger

logger = get_logger()

@dataclass
class Gaussian:
    """A univariate Gaussian distribution.

    Parameters
    ----------
    mu : float
        Mean of the distribution.
    sigma2 : float
        Variance of the distribution.

    The canonical (natural) parameters are computed on demand. For a
    Gaussian with mean μ and variance σ², the canonical parameters are:

    τ = 1/σ², η = μ/σ².
    """

    mu: float
    sigma2: float

    def __post_init__(self) -> None:
        """Validate parameters after initialization."""
        if self.sigma2 <= 0:
            raise ValueError("Variance σ² must be positive")
        logger.info(f"Gaussian initialized: mu={self.mu:.4f} sigma2={self.sigma2:.6f}")

    @classmethod
    def from_canonical(cls, tau: float, eta: float) -> "Gaussian":
        """Create a Gaussian from canonical parameters (τ, η).

        For a univariate Gaussian N(μ, σ²), the canonical parameters are
        τ = 1/σ² and η = μ/σ². This method validates that τ > 0.

        Parameters
        ----------
        tau : float
            Precision (inverse variance) of the Gaussian. Must be > 0.
        eta : float
            Mean times precision of the Gaussian.

        Returns
        -------
        Gaussian
            A Gaussian distribution corresponding to the provided
            canonical parameters.
        """
        if tau <= 0:
            logger.info(
                f"Gaussian.from_canonical invalid tau={tau:.6f} eta={eta:.6f}"
            )
            raise ValueError("Precision τ must be positive")
        mu = eta / tau
        sigma2 = 1.0 / tau
        logger.info(
            f"Gaussian.from_canonical: tau={tau:.6f} eta={eta:.6f} -> "
            f"mu={mu:.4f} sigma2={sigma2:.6f}"
        )
        return cls(mu, sigma2)

    def to_canonical(self) -> Tuple[float, float]:
        """Return the canonical parameters (τ, η) of this Gaussian.

        Returns
        -------
        (tau, eta) : tuple[float, float]
            Precision and mean-times-precision.
        """
        tau = 1.0 / self.sigma2
        eta = self.mu / self.sigma2
        return tau, eta

    def prod(self, other: "Gaussian") -> "Gaussian":
        """Product of two independent Gaussians.

        The product is computed in canonical space where parameters add:
        τ = τ₁ + τ₂, η = η₁ + η₂.
        """
        tau1, eta1 = self.to_canonical()
        tau2, eta2 = other.to_canonical()
        result = Gaussian.from_canonical(tau1 + tau2, eta1 + eta2)
        logger.info(
            f"Gaussian.prod: {self} * {other} -> "
            f"mu={result.mu:.4f} sigma2={result.sigma2:.6f}"
        )
        return result

    def __mul__(self, other: "Gaussian") -> "Gaussian":  # type: ignore[override]
        """Alias for :meth:`prod` (product of independent Gaussians)."""
        return self.prod(other)

    def __truediv__(self, other: "Gaussian") -> "Gaussian":  # type: ignore[override]
        """Alias for :meth:`divide` (division of independent Gaussians)."""
        return self.divide(other)

    def divide(self, other: "Gaussian") -> "Gaussian":
        """Divide this Gaussian by another (independent) Gaussian.

        Division in canonical space subtracts parameters:
        τ = τ₁ − τ₂, η = η₁ − η₂. The resulting τ must be strictly
        positive; otherwise a valid Gaussian does not exist.
        """
        tau1, eta1 = self.to_canonical()
        tau2, eta2 = other.to_canonical()
        result_tau = tau1 - tau2
        result_eta = eta1 - eta2
        if result_tau <= 0:
            logger.info(
                f"Gaussian.divide invalid: numerator={self} denominator={other} "
                f"result_tau={result_tau:.6f}"
            )
            raise ValueError(
                "Resulting precision must be positive; attempted invalid division."
            )
        result = Gaussian.from_canonical(result_tau, result_eta)
        logger.info(
            f"Gaussian.divide: {self} / {other} -> "
            f"mu={result.mu:.4f} sigma2={result.sigma2:.6f}"
        )
        return result

    @property
    def sigma(self) -> float:
        """Return the standard deviation (σ) of this Gaussian."""
        return self.sigma2 ** 0.5

    def with_added_variance(self, s2: float) -> "Gaussian":
        """Return a new Gaussian with variance increased by ``s2``.

        Parameters
        ----------
        s2 : float
            Amount of variance to add. The resulting variance must be
            strictly positive.
        """
        sigma2_new = self.sigma2 + s2
        if sigma2_new <= 0:
            logger.info(
                f"Gaussian.with_added_variance invalid s2={s2:.6f} "
                f"current_sigma2={self.sigma2:.6f}"
            )
            raise ValueError("Resulting variance must be positive")
        result = Gaussian(self.mu, sigma2_new)
        logger.info(
            f"Gaussian.with_added_variance: mu={result.mu:.4f} "
            f"sigma2={result.sigma2:.6f} (+{s2:.6f})"
        )
        return result

    def __repr__(self) -> str:
        return f"Gaussian(mu={self.mu:.4f}, sigma={self.sigma:.4f})"
