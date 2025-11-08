"""Message objects used in expectation propagation.

In the EP algorithm for TrueSkill each edge in the factor graph
maintains a *message* from a factor to a variable and another message
from the variable to the factor. Messages are univariate Gaussians
represented in canonical form (τ, η). Multiplying messages corresponds
to adding canonical parameters, and dividing corresponds to subtracting
canonical parameters.

This module defines a thin wrapper around :class:`~trueskill_ep.math.gaussian.Gaussian`
for convenience. Messages can be combined via multiplication and
division, yielding new messages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from ..math.gaussian import Gaussian


@dataclass
class Message:
    """A Gaussian message flowing along an EP factor-graph edge.

    Parameters
    ----------
    gaussian : Gaussian
        The Gaussian distribution representing the message.
    """

    gaussian: Gaussian

    @property
    def tau(self) -> float:
        """Return the precision parameter τ of the message."""
        tau, _ = self.gaussian.to_canonical()
        return tau

    @property
    def eta(self) -> float:
        """Return the natural parameter η of the message."""
        _, eta = self.gaussian.to_canonical()
        return eta

    def __mul__(self, other: "Message") -> "Message":
        """Multiply two messages (independent) and return a new message."""
        return Message(self.gaussian * other.gaussian)

    def __truediv__(self, other: "Message") -> "Message":
        """Divide this message by another message."""
        return Message(self.gaussian / other.gaussian)

    def to_gaussian(self) -> Gaussian:
        """Return the underlying Gaussian distribution of this message."""
        return self.gaussian

    def __repr__(self) -> str:
        return f"Message(tau={self.tau:.4f}, eta={self.eta:.4f})"