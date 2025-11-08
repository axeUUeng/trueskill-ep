from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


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

    @staticmethod
    def from_canonical(tau: float, eta: float) -> "Gaussian":
        """Create a Gaussian from canonical parameters.

        Parameters
        ----------
        tau : float
            Precision (inverse variance) of the Gaussian.
        eta : float
            Mean times precision of the Gaussian.

        Returns
        -------
        Gaussian
            A Gaussian distribution corresponding to the provided
            canonical parameters.
        """
        # Avoid division by zero for degenerate Gaussians
        if tau <= 0:
            raise ValueError("Precision τ must be positive")
        mu = eta / tau
        sigma2 = 1.0 / tau
        return Gaussian(mu, sigma2)

    def to_canonical(self) -> Tuple[float, float]:
        """Return the canonical parameters (τ, η) of this Gaussian."""
        if self.sigma2 <= 0:
            raise ValueError("Variance must be positive")
        tau = 1.0 / self.sigma2
        eta = self.mu / self.sigma2
        return tau, eta

    def __mul__(self, other: "Gaussian") -> "Gaussian":  # type: ignore[override]
        """Multiply two Gaussians (independent) and return the resulting Gaussian.

        Since the product of two Gaussians (with independent priors) is
        proportional to another Gaussian, we can combine them by adding
        their canonical parameters.
        """
        tau1, eta1 = self.to_canonical()
        tau2, eta2 = other.to_canonical()
        return Gaussian.from_canonical(tau1 + tau2, eta1 + eta2)

    def __truediv__(self, other: "Gaussian") -> "Gaussian":  # type: ignore[override]
        """Divide this Gaussian by another Gaussian.

        Division corresponds to subtracting canonical parameters, which
        implements the removal of a message in EP.
        """
        tau1, eta1 = self.to_canonical()
        tau2, eta2 = other.to_canonical()
        result_tau = tau1 - tau2
        result_eta = eta1 - eta2
        if result_tau <= 0:
            raise ValueError(
                "Resulting precision must be positive; attempted invalid division."
            )
        return Gaussian.from_canonical(result_tau, result_eta)

    @property
    def sigma(self) -> float:
        """Return the standard deviation (σ) of this Gaussian."""
        return self.sigma2 ** 0.5

    def __repr__(self) -> str:
        return f"Gaussian(mu={self.mu:.4f}, sigma={self.sigma:.4f})"