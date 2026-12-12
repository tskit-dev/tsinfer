"""Breakpoint intervals on inferred and rewritten edges."""

import numpy as np
import pytest
import tskit

from tsinfer import arg_ops, edge_bounds, pipeline


class TestEdgeBounds:
    def test_struct_layout(self):
        values = edge_bounds.metadata(10, 11, 200, 250)
        assert (
            edge_bounds.SCHEMA.encode_row(values)
            == np.array([10, 11, 200, 250], dtype="<i4").tobytes()
        )

    @pytest.mark.parametrize(("left", "right"), [(0.5, 10), (0, 2**31)])
    def test_unrepresentable_imported_coordinates(self, left, right):
        edges = tskit.EdgeTable()
        edges.add_row(left, right, 1, 0)
        with pytest.raises(ValueError, match="int32"):
            edge_bounds.initialise(edges)

    def test_foreign_metadata(self):
        edges = tskit.EdgeTable()
        edges.add_row(0, 10, 1, 0, metadata=b"original")
        with pytest.raises(ValueError, match="incompatible breakpoint schema"):
            edge_bounds.initialise(edges)
        assert edges[0].metadata == b"original"

    @pytest.fixture
    def panel(self):
        # Two children with the same called path but different uncertainty.
        t = tskit.TableCollection(100)
        t.metadata_schema = tskit.MetadataSchema.permissive_json()
        t.metadata = {"sequence_intervals": [[10, 90]]}
        t.edges.metadata_schema = edge_bounds.SCHEMA
        for age in [0, 0, 1, 1]:
            t.nodes.add_row(time=age, flags=int(age == 0))
        for child, lo, hi in [(0, 40, 60), (1, 45, 65)]:
            t.edges.add_row(0, 50, 2, child, metadata=edge_bounds.metadata(0, 0, lo, hi))
            t.edges.add_row(
                50, 100, 3, child, metadata=edge_bounds.metadata(lo, hi, 100, 100)
            )
        t.sort()
        return t.tree_sequence()

    def test_compression(self, panel):
        ts = arg_ops.compress_paths(panel)
        for e in ts.edges():
            if e.child == 4:
                lo, hi = 50, 50
            else:
                lo, hi = [(40, 60), (45, 65)][e.child]
            if e.right == 50:
                assert e.metadata == edge_bounds.metadata(0, 0, lo, hi)
            else:
                assert e.metadata == edge_bounds.metadata(lo, hi, 100, 100)

    def test_clipping(self, panel):
        clipped = pipeline._erase_flanks(panel)
        for e in clipped.edges():
            lo, hi = [(40, 60), (45, 65)][e.child]
            if e.right == 50:
                assert e.metadata == edge_bounds.metadata(10, 10, lo, hi)
            else:
                assert e.metadata == edge_bounds.metadata(lo, hi, 90, 90)
