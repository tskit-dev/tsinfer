"""Intervals are indexed by sites, while edge coordinates are absolute."""

import itertools

import numpy as np
import pytest
import tskit

from tsinfer import arg_builder, breakpoints


class TestBreakpoints:
    @pytest.fixture
    def panel(self):
        tables = tskit.TableCollection(100)
        tables.edges.metadata_schema = arg_builder.EDGE_METADATA_SCHEMA
        for time in [0, 0, 0, 1, 1, 1, 2]:
            tables.nodes.add_row(time=time, flags=int(time == 0))
        for x in [2, 4, 10, 30, 31, 72, 81, 99]:
            tables.sites.add_row(x, "A")
        for u in [3, 4, 5]:
            tables.edges.add_row(0, 100, 6, u, metadata=arg_builder.edge_metadata(0, 0))
        for child, start, end, x, lo, hi in [
            (0, 3, 4, 10, 4, 31),
            (1, 4, 3, 31, 30, 72),
            (2, 3, 5, 72, 31, 81),
        ]:
            tables.edges.add_row(
                0, x, start, child, metadata=arg_builder.edge_metadata(0, 0)
            )
            tables.edges.add_row(
                x, 100, end, child, metadata=arg_builder.edge_metadata(lo, hi)
            )
        tables.sort()
        return tables

    def switches(self, ts):
        return [min(e.right for e in ts.edges() if e.child == u) for u in ts.samples()]

    def test_strategies(self, panel):
        ts = panel.tree_sequence()
        shared = breakpoints.resolve_breakpoints(ts)
        assert self.switches(shared) == [31, 31, 31]
        pair = breakpoints.resolve_breakpoints(ts, strategy="pair")
        assert self.switches(pair) == [31, 31, 72]
        middle = breakpoints.resolve_breakpoints(ts, strategy="middle")
        assert self.switches(middle) == [10, 31, 72]
        assert self.switches(ts) == [10, 31, 72]
        for edge in shared.edges():
            assert edge.metadata == arg_builder.edge_metadata(edge.left, edge.left)
        assert breakpoints.resolve_breakpoints(shared) is shared

    def test_extension(self, panel):
        edges = panel.edges
        edges.drop_metadata()
        edges.metadata_schema = tskit.MetadataSchema(None)
        arg_builder.initialise_edge_metadata(edges)
        ts = panel.tree_sequence()
        assert breakpoints.resolve_breakpoints(ts) is ts
        out = breakpoints.resolve_breakpoints(ts, extend=True)
        assert self.switches(out) == [31, 31, 31]

    def test_allele_barriers(self, panel):
        # The two donors differ on either side of the second switch.
        panel.mutations.add_row(3, 3, "G")
        panel.mutations.add_row(4, 4, "C")
        ts = panel.tree_sequence()
        for strategy in ["shared", "pair", "middle"]:
            result = breakpoints.resolve_breakpoints(ts, strategy=strategy)
            np.testing.assert_array_equal(result.genotype_matrix(), ts.genotype_matrix())
            assert self.switches(result)[1] == 31

    def test_missing_parent(self, panel):
        edges = panel.edges
        for i, edge in enumerate(edges):
            if edge.child == 5:
                edges[i] = edge.replace(
                    left=72, metadata=arg_builder.edge_metadata(72, 72)
                )
        ts = panel.tree_sequence()
        result = breakpoints.resolve_breakpoints(ts)
        assert self.switches(result)[2] == 72

    def test_recurrent_mutation(self, panel):
        # Both parents carry G. The back mutation changes mutation parent.
        panel.mutations.add_row(2, 3, "G")
        panel.mutations.add_row(2, 4, "G")
        panel.mutations.add_row(2, 0, "A", parent=1)
        ts = panel.tree_sequence()
        result = breakpoints.resolve_breakpoints(ts)
        assert ts.mutation(ts.mutation(2).parent).node == 4
        assert result.mutation(result.mutation(2).parent).node == 3
        np.testing.assert_array_equal(result.genotype_matrix(), ts.genotype_matrix())

    def test_skip(self, panel):
        child = panel.nodes.add_row(flags=1, time=0)
        panel.edges.add_row(0, 1, 3, child, metadata=arg_builder.edge_metadata(0, 0))
        panel.edges.add_row(1, 5, 4, child, metadata=arg_builder.edge_metadata(1, 1))
        panel.edges.add_row(5, 100, 4, child, metadata=arg_builder.edge_metadata(5, 5))
        panel.sort()
        ts = panel.tree_sequence()
        out = breakpoints.resolve_breakpoints(ts)
        assert sorted(e.left for e in out.edges() if e.child == child) == [0, 1, 5]

    def test_invalid(self, panel):
        with pytest.raises(ValueError, match="strategy"):
            breakpoints.resolve_breakpoints(panel.tree_sequence(), strategy="unknown")
        panel.edges.drop_metadata()
        panel.edges.metadata_schema = tskit.MetadataSchema(None)
        with pytest.raises(ValueError, match="raw match"):
            breakpoints.resolve_breakpoints(panel.tree_sequence())

    def test_minimum_cover(self):
        sites = range(5)
        intervals = list(itertools.combinations_with_replacement(sites, 2))
        for windows in itertools.combinations(intervals, 3):
            switches = [
                breakpoints._Switch(i, i + 1, lo, lo, hi)
                for i, (lo, hi) in enumerate(windows)
            ]
            selected = set()
            for switch, point in breakpoints._shared(switches):
                assert switch.lower <= point <= switch.upper
                selected.add(point)
            for smaller in itertools.combinations(sites, len(selected) - 1):
                assert any(
                    not any(lo <= point <= hi for point in smaller) for lo, hi in windows
                )
