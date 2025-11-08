"""Simple data structures to represent a factor graph for TrueSkill.

In expectation propagation we maintain a bipartite graph of factor nodes
and variable nodes. Each factor is connected to one or more variables.
Messages are passed along edges in both directions during each EP
iteration. This module defines minimal classes to capture this
structure. The implementation here is intentionally lightweight; it
supports only what is needed for single-match updates. A full
multi-match schedule can be built in :mod:`schedule` on top of these
primitives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from ..math.gaussian import Gaussian
from ..core.messages import Message


@dataclass
class Variable:
    """A variable node in the factor graph.

    Attributes
    ----------
    name : str
        Identifier for debugging.
    marginal : Gaussian
        Current belief about the variable (posterior marginal).
    factors : List['Factor']
        List of neighbouring factors.
    messages : Dict['Factor', Message]
        Messages received from factors. Each factor sends one message
        to this variable. Multiplying all incoming messages (except from
        the target factor) yields the outgoing message to the target
        factor.
    """

    name: str
    marginal: Gaussian
    factors: List["Factor"] = field(default_factory=list)
    messages: Dict["Factor", Message] = field(default_factory=dict)

    def update_message(self, factor: "Factor") -> Message:
        """Compute the outgoing message from this variable to `factor`.

        This is the product of all incoming messages to this variable
        except the one from `factor`, multiplied by the prior marginal.
        """
        # Start with the variable's marginal divided by the incoming message
        # from the target factor (if any). This implements message division.
        msg = self.marginal
        if factor in self.messages:
            msg = msg / self.messages[factor].to_gaussian()
        return Message(msg)

    def update_marginal(self):
        """Recompute the variable marginal as the product of all incoming messages.

        This method should be called after receiving updated messages from
        neighbouring factors. It multiplies the prior marginal by all
        incoming messages.
        """
        belief = self.marginal
        for msg in self.messages.values():
            belief = belief * msg.to_gaussian()
        self.marginal = belief


@dataclass
class Factor:
    """A factor node in the factor graph.

    Attributes
    ----------
    name : str
        Identifier for debugging.
    neighbours : List[Variable]
        Variable nodes connected to this factor.
    """

    name: str
    neighbours: List[Variable]

    def update_messages(self):
        """Perform EP update for this factor.

        A concrete factor subclass should override this method to send
        updated messages to each neighbouring variable.
        """
        raise NotImplementedError