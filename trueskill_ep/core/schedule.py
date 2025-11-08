"""EP update schedule for a single match.

Expectation propagation requires passing messages through all factors in
a consistent order. For the TrueSkill factor graph of a single match
involving two teams, a common schedule is:

1. From the **skill** variables to the **performance** factors.
2. From the **performance** factors to the **team sum** factors.
3. From the **team sum** factors to the **difference** factor.
4. From the **difference** factor to the **outcome** factor (forward).
5. Then in reverse order: from the **outcome** factor back to the
   difference, team sum, performance and skill variables.

This module provides helper functions to orchestrate these message
updates for a single match. A full multiple-match rating loop is
implemented in :mod:`ep` and :mod:`ratings`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List


@dataclass
class Schedule:
    """A simple container for an EP update schedule.

    Schedules are represented as an ordered list of callable steps. Each
    step should perform the update of a single factor and propagate
    messages to neighbouring variables.
    """

    steps: List[callable]

    def run(self):
        """Execute all steps in order."""
        for step in self.steps:
            step()


@dataclass
class MatchSchedule(Schedule):
    """Concrete schedule for a single 1v1 match.

    This lightweight schedule wires the logical order of updates. It is
    deliberately minimal and delegates math to factor helpers.
    """

    steps: List[Callable[[], None]]

    @classmethod
    def build(cls, steps: List[Callable[[], None]]) -> "MatchSchedule":
        return cls(steps=steps)
