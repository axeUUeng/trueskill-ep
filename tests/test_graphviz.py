"""Smoke tests for the factor-graph GraphViz visualizer."""

from trueskill_ep.viz.graphviz import match_factor_graph


def test_match_factor_graph_contains_expected_nodes():
    g = match_factor_graph(["Alice"], ["Bob"])
    src = g.source
    # Variable nodes
    assert "s:Alice" in src
    assert "p:Alice" in src
    assert "s:Bob" in src
    assert "p:Bob" in src
    assert "t:A" in src
    assert "t:B" in src
    assert "d" in src
    # Factor nodes
    assert "f:Perf:Alice" in src
    assert "f:Perf:Bob" in src
    assert "f:TeamA" in src
    assert "f:TeamB" in src
    assert "f:Diff" in src
    assert "f:Outcome" in src

