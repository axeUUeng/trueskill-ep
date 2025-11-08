"""GraphViz visualizer for the TrueSkill-EP factor graph.

This module builds a DOT representation of the factor graph for a single
match (1v1 or teams) and optionally renders it via the `graphviz`
package if available. It degrades gracefully to a lightweight internal
DOT builder when the dependency is missing.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import os

try:
    import graphviz as _gv  # type: ignore
except Exception:  # pragma: no cover - fallback when graphviz isn't installed
    _gv = None  # type: ignore


class _SimpleDigraph:
    """Very small fallback that mimics a subset of graphviz.Digraph.

    Only features required by the tests are implemented: creating nodes
    and edges, clusters via `subgraph(name='cluster_X')`, and exposing a
    `.source` DOT string.
    """

    def __init__(self, name: str = "G") -> None:
        self.name = name
        self._lines: list[str] = [f"digraph {name} {{"]
        self._indent = "  "

    @property
    def source(self) -> str:
        return "\n".join(self._lines + ["}"])

    def attr(self, rankdir: str | None = None) -> None:
        if rankdir:
            self._lines.append(f"{self._indent}rankdir={rankdir}")

    def node(self, name: str, label: str | None = None, shape: str | None = None) -> None:
        attrs = []
        if label is not None:
            attrs.append(f'label="{label}"')
        if shape is not None:
            attrs.append(f'shape={shape}')
        attr_str = f" [{', '.join(attrs)}]" if attrs else ""
        self._lines.append(f"{self._indent}" + f"\"{name}\"{attr_str}")

    def edge(self, u: str, v: str, label: str | None = None) -> None:
        attr = f" [label=\"{label}\"]" if label is not None else ""
        self._lines.append(f"{self._indent}\"{u}\" -> \"{v}\"{attr}")

    class _Subgraph:
        def __init__(self, parent: "_SimpleDigraph", name: str) -> None:
            self.parent = parent
            self.name = name
            self._lines: list[str] = [f"  subgraph \"{name}\" {{"]

        def attr(self, label: str | None = None, style: str | None = None) -> None:
            if label is not None:
                self._lines.append(f"    label=\"{label}\"")
            if style is not None:
                self._lines.append(f"    style=\"{style}\"")

        def node(self, name: str, label: str | None = None, shape: str | None = None) -> None:
            attrs = []
            if label is not None:
                attrs.append(f'label="{label}"')
            if shape is not None:
                attrs.append(f'shape={shape}')
            attr_str = f" [{', '.join(attrs)}]" if attrs else ""
            self._lines.append(f"    \"{name}\"{attr_str}")

        def edge(self, u: str, v: str, label: str | None = None) -> None:
            attr = f" [label=\"{label}\"]" if label is not None else ""
            self._lines.append(f"    \"{u}\" -> \"{v}\"{attr}")

        def __enter__(self) -> "_SimpleDigraph._Subgraph":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            self.parent._lines.extend(self._lines + ["  }"])

    def subgraph(self, name: str) -> "_SimpleDigraph._Subgraph":
        return _SimpleDigraph._Subgraph(self, name)


def _make_digraph(name: str = "match"):
    if _gv is not None:  # pragma: no cover - exercised if graphviz is present
        return _gv.Digraph(name=name)
    return _SimpleDigraph(name=name)


def match_factor_graph(
    team_a: Sequence[str],
    team_b: Sequence[str],
    show_ids: bool = False,
    show_messages: bool = False,
) -> "object":
    """Build a factor graph for a single match as a DOT graph object.

    Variables use circle shape; factors use box shape. Team A and Team B
    nodes are placed in separate clusters for readability.

    Node naming convention:
      - s:<player>, p:<player>
      - f:Perf:<player>
      - f:TeamA, f:TeamB, t:A, t:B
      - f:Diff, d, f:Outcome
    """
    g = _make_digraph("match")
    try:
        g.attr(rankdir="LR")  # type: ignore[attr-defined]
    except Exception:
        pass

    def var(node: str, label: str | None = None) -> None:
        g.node(node, label=label or node, shape="circle")  # type: ignore[attr-defined]

    def fac(node: str, label: str | None = None) -> None:
        g.node(node, label=label or node, shape="box")  # type: ignore[attr-defined]

    # Players → performance factors → performances
    with g.subgraph(name="cluster_A") as A:  # type: ignore[attr-defined]
        A.attr(label="Team A", style="dashed")  # type: ignore[attr-defined]
        for pid in team_a:
            s_name = f"s:{pid}"
            p_name = f"p:{pid}"
            f_perf = f"f:Perf:{pid}"
            var(s_name)
            fac(f_perf, "Perf")
            var(p_name)
            g.edge(s_name, f_perf)  # type: ignore[attr-defined]
            g.edge(f_perf, p_name)  # type: ignore[attr-defined]
        fac("f:TeamA", "TeamSum")
        var("t:A", "t:A")
        for pid in team_a:
            g.edge(f"p:{pid}", "f:TeamA")  # type: ignore[attr-defined]
        g.edge("f:TeamA", "t:A")  # type: ignore[attr-defined]

    with g.subgraph(name="cluster_B") as B:  # type: ignore[attr-defined]
        B.attr(label="Team B", style="dashed")  # type: ignore[attr-defined]
        for pid in team_b:
            s_name = f"s:{pid}"
            p_name = f"p:{pid}"
            f_perf = f"f:Perf:{pid}"
            var(s_name)
            fac(f_perf, "Perf")
            var(p_name)
            g.edge(s_name, f_perf)  # type: ignore[attr-defined]
            g.edge(f_perf, p_name)  # type: ignore[attr-defined]
        fac("f:TeamB", "TeamSum")
        var("t:B", "t:B")
        for pid in team_b:
            g.edge(f"p:{pid}", "f:TeamB")  # type: ignore[attr-defined]
        g.edge("f:TeamB", "t:B")  # type: ignore[attr-defined]

    # Difference and outcome
    fac("f:Diff", "Diff")
    var("d", "d")
    g.edge("t:A", "f:Diff")  # type: ignore[attr-defined]
    g.edge("t:B", "f:Diff")  # type: ignore[attr-defined]
    g.edge("f:Diff", "d")  # type: ignore[attr-defined]

    fac("f:Outcome", "Outcome")
    g.edge("f:Outcome", "d")  # type: ignore[attr-defined]

    if show_messages:
        # Annotate main edges with placeholders for (tau, eta)
        for pid in list(team_a) + list(team_b):
            g.edge(f"s:{pid}", f"f:Perf:{pid}", label="τ,η")  # type: ignore[attr-defined]
            g.edge(f"f:Perf:{pid}", f"p:{pid}", label="τ,η")  # type: ignore[attr-defined]
        for pid in team_a:
            g.edge(f"p:{pid}", "f:TeamA", label="τ,η")  # type: ignore[attr-defined]
        for pid in team_b:
            g.edge(f"p:{pid}", "f:TeamB", label="τ,η")  # type: ignore[attr-defined]
        g.edge("t:A", "f:Diff", label="τ,η")  # type: ignore[attr-defined]
        g.edge("t:B", "f:Diff", label="τ,η")  # type: ignore[attr-defined]
        g.edge("f:Diff", "d", label="τ,η")  # type: ignore[attr-defined]
        g.edge("f:Outcome", "d", label="τ,η")  # type: ignore[attr-defined]

    return g


def render_graph(g: object, path: str, format: str = "svg") -> str:
    """Render the given graph to ``path`` using GraphViz if available.

    Returns the output file path (path + ".<format>"). If the system
    `dot` executable is not installed or the Python `graphviz` package
    is missing, writes a ``.dot`` file and raises a clear error that
    hints how to install Graphviz.
    """
    # graphviz Python binding available and object matches
    if _gv is not None and isinstance(g, _gv.Digraph):  # type: ignore[attr-defined]
        try:
            g.format = format  # type: ignore[attr-defined]
            out = g.render(path, cleanup=True)  # type: ignore[attr-defined]
            return out
        except Exception as e:  # missing dot or render failure
            dot_path = path + ".dot"
            with open(dot_path, "w", encoding="utf-8") as f:
                f.write(g.source)  # type: ignore[attr-defined]
            raise RuntimeError(
                "Graphviz 'dot' not found. Install Graphviz system binary and the 'graphviz' Python package."
            ) from e

    # Fallback path: write DOT text
    dot_path = path + ".dot"
    src = getattr(g, "source", None)
    if not isinstance(src, str):
        raise TypeError("Unsupported graph object: missing 'source' string")
    with open(dot_path, "w", encoding="utf-8") as f:
        f.write(src)
    # Return the dot file path since rendering isn't possible
    return dot_path

