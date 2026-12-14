"""Tests for the persistent matching panel and its exported tables."""

import helpers
import numpy as np
import pytest
import tskit

from tsinfer import arg_builder, matching, pipeline, vcz


def _make_builder(nodes, edges, sites=None, mutations=None, sequence_length=100):
    """Build a panel from lists of (flags, time) and
    (left, right, parent, child) tuples."""
    tables = tskit.TableCollection(sequence_length=sequence_length)
    for flags, time in nodes:
        tables.nodes.add_row(flags=flags, time=time)
    for left, right, parent, child in edges:
        tables.edges.add_row(left=left, right=right, parent=parent, child=child)
    if sites is not None:
        for pos, ancestral in sites:
            tables.sites.add_row(position=pos, ancestral_state=ancestral)
    if mutations is not None:
        for site, node, derived in mutations:
            tables.mutations.add_row(site=site, node=node, derived_state=derived)
    return arg_builder.ArgBuilder(tables)


class TestIsPcAncestor:
    def test_zero_flags(self):
        assert not arg_builder.is_pc_ancestor(0)

    def test_sample_flag(self):
        assert not arg_builder.is_pc_ancestor(tskit.NODE_IS_SAMPLE)

    def test_pc_flag(self):
        assert arg_builder.is_pc_ancestor(arg_builder.NODE_IS_PC_ANCESTOR)

    def test_pc_flag_combined(self):
        assert arg_builder.is_pc_ancestor(
            arg_builder.NODE_IS_PC_ANCESTOR | tskit.NODE_IS_SAMPLE
        )

    def test_other_bits(self):
        for bit in range(32):
            flags = 1 << bit
            if bit == 16:
                assert arg_builder.is_pc_ancestor(flags)
            else:
                assert not arg_builder.is_pc_ancestor(flags)


class TestCompressPaths:
    def test_identical_single_edge_path(self):
        """Two children with identical single-edge path — compressed."""
        builder = _make_builder(
            nodes=[(1, 0), (1, 0), (0, 1.0)],
            edges=[(0, 100, 2, 0), (0, 100, 2, 1)],
        )
        builder.compress_paths()
        result = builder.tree_sequence()
        assert result.num_nodes == 4  # 3 + 1 PC
        # 3 edges: parent->PC, PC->0, PC->1
        assert result.num_edges == 3
        pc_node = result.node(3)
        assert arg_builder.is_pc_ancestor(pc_node.flags)
        assert pc_node.time == 1.0 - arg_builder.PC_ANCESTOR_INCREMENT

    def test_identical_two_edge_path(self):
        """Two children with identical two-edge path — one PC node."""
        builder = _make_builder(
            nodes=[(1, 0), (1, 0), (0, 1.0), (0, 2.0), (0, 2.0)],
            edges=[
                (0, 50, 3, 0),
                (50, 100, 4, 0),
                (0, 50, 3, 1),
                (50, 100, 4, 1),
            ],
        )
        builder.compress_paths()
        result = builder.tree_sequence()
        assert result.num_nodes == 6  # 5 + 1 PC
        # 6 edges: 3->PC, 4->PC, PC->0 x2, PC->1 x2
        assert result.num_edges == 6
        pc_node = result.node(5)
        assert arg_builder.is_pc_ancestor(pc_node.flags)
        assert pc_node.time == 2.0 - arg_builder.PC_ANCESTOR_INCREMENT

    def test_three_children_identical_path(self):
        """Three children with identical path — one PC node."""
        builder = _make_builder(
            nodes=[(1, 0), (1, 0), (1, 0), (0, 2.0)],
            edges=[(0, 100, 3, 0), (0, 100, 3, 1), (0, 100, 3, 2)],
        )
        builder.compress_paths()
        result = builder.tree_sequence()
        assert result.num_nodes == 5  # 4 + 1 PC
        # 4 edges: parent->PC, PC->0, PC->1, PC->2
        assert result.num_edges == 4

    def test_different_paths_not_compressed(self):
        """Children with different edge sets are not compressed."""
        builder = _make_builder(
            nodes=[(1, 0), (1, 0), (0, 1.0), (0, 2.0), (0, 2.0), (0, 2.0)],
            edges=[
                (0, 50, 3, 0),
                (50, 100, 5, 0),  # parent 5 for child 0
                (0, 50, 3, 1),
                (50, 100, 4, 1),  # parent 4 for child 1
            ],
        )
        before = builder.tables.copy()
        assert not builder.compress_paths()
        builder.tables.assert_equals(before)

    def test_no_shared_edges(self):
        """Each child has unique edges — nothing to compress."""
        builder = _make_builder(
            nodes=[(1, 0), (1, 0), (0, 1.0)],
            edges=[(0, 100, 2, 0), (0, 50, 2, 1)],  # different intervals
        )
        before = builder.tables.copy()
        assert not builder.compress_paths()
        builder.tables.assert_equals(before)

    def test_partial_path_overlap_not_compressed(self):
        """Children share some edges but not all — not compressed."""
        # Child 0 has edges: (0,50,P3) and (50,100,P4)
        # Child 1 has edges: (0,50,P3) and (50,100,P5)  ← differs
        builder = _make_builder(
            nodes=[(1, 0), (1, 0), (0, 1.0), (0, 2.0), (0, 2.0), (0, 2.0)],
            edges=[
                (0, 50, 3, 0),
                (50, 100, 4, 0),
                (0, 50, 3, 1),
                (50, 100, 5, 1),
            ],
        )
        before = builder.tables.copy()
        assert not builder.compress_paths()
        builder.tables.assert_equals(before)

    def test_preserves_other_edges(self):
        """Edges for non-compressed children are preserved."""
        builder = _make_builder(
            nodes=[
                (1, 0),
                (1, 0),
                (1, 0),
                (0, 1.0),
                (0, 2.0),
                (0, 2.0),
            ],
            edges=[
                (0, 50, 4, 0),
                (50, 100, 5, 0),
                (0, 50, 4, 1),
                (50, 100, 5, 1),
                (0, 100, 3, 2),  # different path, not shared
            ],
        )
        builder.compress_paths()
        result = builder.tree_sequence()
        assert result.num_nodes == 7  # 6 + 1 PC
        # 6 compressed edges + 1 preserved = 7
        assert result.num_edges == 7

    def test_multiple_groups(self):
        """Two groups of children with different identical paths."""
        # Children 0,1 share path through parent 4
        # Children 2,3 share path through parent 5
        builder = _make_builder(
            nodes=[(1, 0), (1, 0), (1, 0), (1, 0), (0, 2.0), (0, 2.0)],
            edges=[
                (0, 100, 4, 0),
                (0, 100, 4, 1),
                (0, 100, 5, 2),
                (0, 100, 5, 3),
            ],
        )
        builder.compress_paths()
        result = builder.tree_sequence()
        assert result.num_nodes == 8  # 6 + 2 PC
        # 6 edges: 2 * (parent->PC, PC->child, PC->child)
        assert result.num_edges == 6

    def test_time_too_close_skipped(self):
        """Group is skipped when PC ancestor time would not be valid."""
        inc = arg_builder.PC_ANCESTOR_INCREMENT
        builder = _make_builder(
            nodes=[(1, 1.0), (1, 1.0), (0, 1.0 + inc / 2)],
            edges=[(0, 100, 2, 0), (0, 100, 2, 1)],
        )
        before = builder.tables.copy()
        assert not builder.compress_paths()
        builder.tables.assert_equals(before)

    def test_with_mutations(self):
        """Mutations on compressed edges still reference correct nodes."""
        builder = _make_builder(
            nodes=[(1, 0), (1, 0), (0, 1.0)],
            edges=[(0, 100, 2, 0), (0, 100, 2, 1)],
            sites=[(50, "A")],
            mutations=[(0, 0, "T")],
        )
        builder.compress_paths()
        result = builder.tree_sequence()
        assert result.mutation(0).node == 0
        assert result.mutation(0).derived_state == "T"

    def test_no_edges(self):
        """Tree sequence with no edges — nothing to compress."""
        builder = _make_builder(nodes=[(1, 0)], edges=[])
        builder.compress_paths()
        result = builder.tree_sequence()
        assert result.num_nodes == 1
        assert result.num_edges == 0

    def test_min_parent_time_used(self):
        """PC ancestor time uses minimum parent time across the path."""
        builder = _make_builder(
            nodes=[(1, 0), (1, 0), (0, 1.0), (0, 3.0), (0, 5.0)],
            edges=[
                (0, 50, 3, 0),
                (50, 100, 4, 0),
                (0, 50, 3, 1),
                (50, 100, 4, 1),
            ],
        )
        builder.compress_paths()
        result = builder.tree_sequence()
        pc_node = result.node(5)
        assert pc_node.time == 3.0 - arg_builder.PC_ANCESTOR_INCREMENT

    def test_pc_ancestor_flags(self):
        """New PC ancestor nodes have NODE_IS_PC_ANCESTOR flag set."""
        builder = _make_builder(
            nodes=[(1, 0), (1, 0), (0, 1.0)],
            edges=[(0, 100, 2, 0), (0, 100, 2, 1)],
        )
        builder.compress_paths()
        result = builder.tree_sequence()
        for i in range(3):
            assert not arg_builder.is_pc_ancestor(result.node(i).flags)
        assert arg_builder.is_pc_ancestor(result.node(3).flags)


class TestEdgeBounds:
    def test_struct_layout(self):
        values = arg_builder.edge_metadata(10, 11)
        assert (
            arg_builder.EDGE_METADATA_SCHEMA.encode_row(values)
            == np.array([10, 11], dtype="<i4").tobytes()
        )

    @pytest.mark.parametrize(("left", "right"), [(0.5, 10), (2**31, 2**31 + 1)])
    def test_unrepresentable_imported_coordinates(self, left, right):
        edges = tskit.EdgeTable()
        edges.add_row(left, right, 1, 0)
        with pytest.raises(ValueError, match="int32"):
            arg_builder.initialise_edge_metadata(edges)

    def test_large_sequence_end(self):
        edges = tskit.EdgeTable()
        edges.add_row(0, 2**31, 1, 0)
        arg_builder.initialise_edge_metadata(edges)
        assert edges[0].metadata == {"left_min": 0, "left_max": 0}
        assert edges[0].right == 2**31

    def test_resume_previous_checkpoint(self, panel, tmp_path):
        expected = panel.edges.copy()
        panel.edges.clear()
        panel.edges.metadata_schema = arg_builder.PREVIOUS_EDGE_METADATA_SCHEMA
        for edge in expected:
            bounds = dict(
                edge.metadata, right_min=int(edge.right), right_max=int(edge.right)
            )
            panel.edges.add_row(
                edge.left, edge.right, edge.parent, edge.child, metadata=bounds
            )
        checkpoint = tmp_path / "group.trees"
        panel.dump(checkpoint)
        tables = tskit.TableCollection.load(checkpoint)
        builder = arg_builder.ArgBuilder(tables, already_sorted=True)
        builder.tree_sequence().tables.edges.assert_equals(expected)

    def test_foreign_metadata(self):
        edges = tskit.EdgeTable()
        edges.add_row(0, 10, 1, 0, metadata=b"original")
        with pytest.raises(ValueError, match="incompatible breakpoint schema"):
            arg_builder.initialise_edge_metadata(edges)
        assert edges[0].metadata == b"original"

    @pytest.fixture
    def panel(self):
        # Two children with the same called path but different uncertainty.
        t = tskit.TableCollection(100)
        t.metadata_schema = tskit.MetadataSchema.permissive_json()
        t.metadata = {"sequence_intervals": [[10, 90]]}
        t.edges.metadata_schema = arg_builder.EDGE_METADATA_SCHEMA
        for age in [0, 0, 1, 1]:
            t.nodes.add_row(time=age, flags=int(age == 0))
        for child, lo, hi in [(0, 40, 60), (1, 45, 65)]:
            t.edges.add_row(0, 50, 2, child, metadata=arg_builder.edge_metadata(0, 0))
            t.edges.add_row(
                50, 100, 3, child, metadata=arg_builder.edge_metadata(lo, hi)
            )
        t.sort()
        return t

    def test_compression(self, panel):
        builder = arg_builder.ArgBuilder(panel)
        builder.compress_paths()
        for e in builder.tables.edges:
            if e.child == 4:
                lo, hi = 50, 50
            else:
                lo, hi = [(40, 60), (45, 65)][e.child]
            if e.right == 50:
                assert e.metadata == arg_builder.edge_metadata(0, 0)
            else:
                assert e.metadata == arg_builder.edge_metadata(lo, hi)

    def test_clipping(self, panel):
        clipped = pipeline._erase_flanks(panel.tree_sequence())
        for e in clipped.edges():
            lo, hi = [(40, 60), (45, 65)][e.child]
            if e.right == 50:
                assert e.metadata == arg_builder.edge_metadata(10, 10)
            else:
                assert e.metadata == arg_builder.edge_metadata(lo, hi)


class TestAddGroup:
    def setup_method(self):
        self.positions = np.array([10, 20, 30], dtype=np.int32)
        self.seq_len = 100.0
        self.intervals = np.array([[10, 31]], dtype=np.int32)
        self.allele_mapper = vcz.AlleleMapper(3, [["A", "T"]] * 3)

    def _root_tables(self, individuals=None, populations=None):
        return matching.make_root_tables(
            self.seq_len,
            self.positions,
            self.intervals,
            individuals=individuals,
            populations=populations,
            allele_mapper=self.allele_mapper,
        )

    def _simple_match_result(self, parent_id):
        """A MatchResult that copies from parent_id across all sites."""
        left_pos = float(self.positions[0])
        right_pos = self.seq_len
        return matching.MatchResult(
            path=[
                matching.PathSegment(
                    left=left_pos,
                    right=right_pos,
                    parent=parent_id,
                    left_min=left_pos,
                    left_max=left_pos,
                )
            ],
            mutations=[],
        )

    def test_incremental_export_and_checkpoint_bounds(self, tmp_path):
        tables = self._root_tables()
        # Stacked mutations on the same donor. The new leaf's back mutation
        # must inherit the most recent one, even after earlier sites get rows.
        donor = tables.nodes.add_row(time=0.75, metadata={})
        tables.edges.add_row(0, 100, 1, donor, metadata=arg_builder.edge_metadata(0, 0))
        tables.mutations.add_row(site=2, node=donor, derived_state="T")
        tables.mutations.add_row(site=2, node=donor, derived_state="A")
        tables.sort()
        tables.build_index()
        tables.compute_mutation_parents()
        builder = arg_builder.ArgBuilder(tables.copy())
        path = [
            matching.PathSegment(20, 100, donor, 10, 30),
            matching.PathSegment(10, 20, 1, 10, 10),
        ]
        first = matching.MatchResult(path, [matching.Mutation(30, 1)])
        second = matching.MatchResult(
            [matching.PathSegment(10, 100, donor, 10, 10)],
            [matching.Mutation(10, 1), matching.Mutation(30, 1)],
        )
        for i, result in enumerate([first, second]):
            job = helpers.make_match_job(haplotype_index=i, time=0.5)
            builder.add_group([(job, result)], self.allele_mapper)
            actual = builder.tree_sequence()
            child = tables.nodes.add_row(
                time=job.time,
                flags=job.node_flags,
                metadata={
                    "source": job.source,
                    "sample_id": job.sample_id,
                    "ploidy_index": job.ploidy_index,
                },
            )
            for seg in result.path:
                tables.edges.add_row(
                    seg.left,
                    seg.right,
                    seg.parent,
                    child,
                    metadata=arg_builder.edge_metadata(seg.left_min, seg.left_max),
                )
            for mut in result.mutations:
                tables.mutations.add_row(
                    site=int(np.searchsorted(self.positions, mut.position)),
                    node=child,
                    derived_state="T",
                )
            tables.sort()
            tables.build_index()
            tables.compute_mutation_parents()
            actual.tables.assert_equals(tables)
            np.testing.assert_array_equal(
                actual.indexes_edge_insertion_order, tables.indexes.edge_insertion_order
            )
            np.testing.assert_array_equal(
                actual.indexes_edge_removal_order, tables.indexes.edge_removal_order
            )
        checkpoint = tmp_path / "group.trees"
        builder.dump(checkpoint)
        resumed = arg_builder.ArgBuilder(tskit.TableCollection.load(checkpoint))
        resumed.tables.edges.assert_equals(actual.tables.edges)
        resumed.add_group([], self.allele_mapper)
        builder.add_group([], self.allele_mapper)
        resumed.tables.assert_equals(builder.tables)

    def test_parent_breaks_sort_tie_in_next_group(self):
        builder = arg_builder.ArgBuilder(self._root_tables())
        ancestor = self._simple_match_result(1)
        ancestor.mutations = [matching.Mutation(20, 1)]
        group = [(helpers.make_match_job(j), ancestor) for j in range(2)]
        builder.add_group(group, self.allele_mapper)

        child = self._simple_match_result(3)
        child.mutations = [matching.Mutation(20, 0)]
        builder.add_group([(helpers.make_match_job(time=0), child)], self.allele_mapper)
        np.testing.assert_array_equal(builder.tables.mutations.parent, [-1, -1, 1])

        # The two ancestors have the same age. The one with a mutated child
        # comes first the next time tskit sorts mutations.
        expected = builder.tables.copy()
        expected.sort()
        builder.add_group([], self.allele_mapper)
        builder.tables.mutations.assert_equals(expected.mutations)
        np.testing.assert_array_equal(builder.tables.mutations.node, [3, 2, 4])

    def test_new_singleton_skips_parent_computation(self, monkeypatch):
        builder = arg_builder.ArgBuilder(self._root_tables())
        result = self._simple_match_result(1)
        result.mutations = [matching.Mutation(30, 1), matching.Mutation(10, 1)]

        def unexpected_parent_check():
            pytest.fail("Each site has only one mutation")

        monkeypatch.setattr(
            builder.tables, "compute_mutation_parents", unexpected_parent_check
        )
        builder.add_group([(helpers.make_match_job(), result)], self.allele_mapper)
        mutations = builder.tree_sequence().tables.mutations
        np.testing.assert_array_equal(mutations.site, [0, 2])
        np.testing.assert_array_equal(mutations.parent, [tskit.NULL, tskit.NULL])

    def test_compress_before_ordering_edges(self, monkeypatch):
        # Node 3 is younger than node 2. Its shared path comes first in edge
        # order even though the incoming children of node 2 have lower IDs.
        tables = self._root_tables()
        for age, left in [(0.9, 10), (0.8, 20)]:
            donor = tables.nodes.add_row(time=age, metadata={})
            tables.edges.add_row(
                left,
                100,
                1,
                donor,
                metadata=arg_builder.edge_metadata(left, left),
            )
        expected = arg_builder.ArgBuilder(tables.copy())
        builder = arg_builder.ArgBuilder(tables)
        group = [
            (helpers.make_match_job(haplotype_index=j), self._simple_match_result(donor))
            for j, donor in enumerate([2, 2, 3, 3])
        ]
        expected.add_group(group, self.allele_mapper)
        assert expected.compress_paths()

        def unexpected_merge(*args):
            pytest.fail("Compression already restored edge order")

        monkeypatch.setattr(builder, "_merge_edges", unexpected_merge)
        builder.add_group(group, self.allele_mapper, path_compression=True)
        ts = builder.tree_sequence()
        ts.tables.assert_equals(expected.tables)
        assert ts.at(30).parent(6) == 8
        assert ts.at(30).parent(4) == 9

    def test_merge_keeps_ordered_prefix(self, monkeypatch):
        tables = self._root_tables()
        # Start with an empty edge table. The first group can append directly.
        tables.edges.clear()
        builder = arg_builder.ArgBuilder(tables)
        truncations = []
        truncate = tskit.EdgeTable.truncate

        def record_truncate(edges, size):
            truncations.append(size)
            return truncate(edges, size)

        monkeypatch.setattr(tskit.EdgeTable, "truncate", record_truncate)
        job = helpers.make_match_job(time=0.5)
        builder.add_group([(job, self._simple_match_result(1))], self.allele_mapper)
        assert truncations == []
        # Insert a younger donor's block before the old edge, then add a
        # second child of that donor. The first row stays in place.
        job = helpers.make_match_job(time=0.25)
        for _ in range(2):
            builder.add_group([(job, self._simple_match_result(2))], self.allele_mapper)
        assert truncations == [0, 1]
        assert list(tables.edges.parent) == [2, 2, 1]
        assert list(tables.edges.child) == [3, 4, 2]
        assert builder.tree_sequence().at(30).parent(4) == 2

    def test_empty_copying_path(self):
        tables = self._root_tables()
        builder = arg_builder.ArgBuilder(tables)
        before = len(tables.edges)
        builder.add_group(
            [(helpers.make_match_job(), matching.MatchResult([], []))],
            self.allele_mapper,
        )
        assert builder.tables is tables
        assert len(tables.edges) == before
        assert builder.tree_sequence().num_nodes == 3

    def test_failed_group_can_be_retried(self):
        builder = arg_builder.ArgBuilder(self._root_tables())
        result = self._simple_match_result(1)
        result.mutations = [matching.Mutation(25, 1)]
        job = helpers.make_match_job()
        result.path[0].parent = len(builder.tables.nodes)
        with pytest.raises(ValueError, match="previous panel"):
            builder.add_group([(job, result)], self.allele_mapper)
        result.path[0].parent = 1
        with pytest.raises(ValueError, match="inference site"):
            builder.add_group([(job, result)], self.allele_mapper)
        result.mutations = [matching.Mutation(20, 1)]
        expected = arg_builder.ArgBuilder(self._root_tables())
        expected.add_group([(job, result)], self.allele_mapper)
        builder.add_group([(job, result)], self.allele_mapper)
        builder.tables.assert_equals(expected.tables)

    def test_node_count_increases(self):
        builder = arg_builder.ArgBuilder(self._root_tables())
        assert len(builder.tables.nodes) == 2  # ultimate root + virtual root

        job = helpers.make_match_job(time=0.5)
        builder.add_group(
            paired_results=[(job, self._simple_match_result(1))],
            allele_mapper=self.allele_mapper,
        )
        assert len(builder.tables.nodes) == 3

    def test_copy_edge(self):
        builder = arg_builder.ArgBuilder(self._root_tables())
        job = helpers.make_match_job(time=0.5)
        builder.add_group(
            paired_results=[(job, self._simple_match_result(1))],
            allele_mapper=self.allele_mapper,
        )
        edge = builder.tables.edges[0]
        assert (edge.left, edge.right, edge.parent, edge.child) == (10, 100, 1, 2)

    def test_derived_mutation(self):
        builder = arg_builder.ArgBuilder(self._root_tables())
        result_with_mut = matching.MatchResult(
            path=[
                matching.PathSegment(
                    left=10.0, right=100.0, parent=1, left_min=10.0, left_max=10.0
                )
            ],
            mutations=[matching.Mutation(position=20.0, derived_state=1)],
        )
        job = helpers.make_match_job(time=0.5)
        builder.add_group(
            paired_results=[(job, result_with_mut)],
            allele_mapper=self.allele_mapper,
        )
        mutation = builder.tables.mutations[0]
        assert (mutation.site, mutation.node, mutation.derived_state) == (1, 2, "T")

    def test_individual_creation_diploid(self):
        individuals = [{"source": "test", "sample_id": "s0"}]
        builder = arg_builder.ArgBuilder(self._root_tables(individuals=individuals))
        r1 = self._simple_match_result(1)
        r2 = self._simple_match_result(1)
        j1 = helpers.make_match_job(
            haplotype_index=0,
            time=0.0,
            ploidy_index=0,
            sample_id="s0",
            individual_id=0,
        )
        j2 = helpers.make_match_job(
            haplotype_index=1,
            time=0.0,
            ploidy_index=1,
            sample_id="s0",
            individual_id=0,
        )
        builder.add_group(
            paired_results=[(j1, r1), (j2, r2)],
            allele_mapper=self.allele_mapper,
        )
        assert len(builder.tables.individuals) == 1
        ind = builder.tree_sequence().individual(0)
        assert len(ind.nodes) == 2

    def test_metadata_preserved(self):
        builder = arg_builder.ArgBuilder(self._root_tables())
        assert "sequence_intervals" in builder.tables.metadata
        job = helpers.make_match_job(time=0.5)
        builder.add_group(
            paired_results=[(job, self._simple_match_result(1))],
            allele_mapper=self.allele_mapper,
        )
        meta = builder.tables.metadata
        assert "sequence_intervals" in meta

    def test_no_individual_when_individual_id_none(self):
        builder = arg_builder.ArgBuilder(self._root_tables())
        r1 = self._simple_match_result(1)
        r2 = self._simple_match_result(1)
        j1 = helpers.make_match_job(haplotype_index=0, time=0.0, individual_id=None)
        j2 = helpers.make_match_job(haplotype_index=1, time=0.0, individual_id=None)
        builder.add_group(
            paired_results=[(j1, r1), (j2, r2)],
            allele_mapper=self.allele_mapper,
        )
        assert len(builder.tables.individuals) == 0

    def test_sites_preserved(self):
        builder = arg_builder.ArgBuilder(self._root_tables())
        job = helpers.make_match_job(time=0.5)
        builder.add_group(
            paired_results=[(job, self._simple_match_result(1))],
            allele_mapper=self.allele_mapper,
        )
        assert len(builder.tables.sites) == len(self.positions)
        np.testing.assert_array_equal(builder.tables.sites.position, self.positions)

    def test_multiple_individuals(self):
        individuals = [
            {"source": "test", "sample_id": "s0"},
            {"source": "test", "sample_id": "s1"},
        ]
        builder = arg_builder.ArgBuilder(self._root_tables(individuals=individuals))
        results = [self._simple_match_result(1) for _ in range(4)]
        jobs = [
            helpers.make_match_job(
                haplotype_index=i,
                time=0.0,
                ploidy_index=i % 2,
                sample_id="s0" if i < 2 else "s1",
                individual_id=0 if i < 2 else 1,
            )
            for i in range(4)
        ]
        builder.add_group(
            paired_results=list(zip(jobs, results)),
            allele_mapper=self.allele_mapper,
        )
        assert len(builder.tables.individuals) == 2

    def test_node_metadata_from_job(self):
        builder = arg_builder.ArgBuilder(self._root_tables())
        job = helpers.make_match_job(
            time=0.5,
            source="my_source",
            sample_id="sample_42",
            ploidy_index=1,
        )
        result = self._simple_match_result(1)
        builder.add_group(
            paired_results=[(job, result)], allele_mapper=self.allele_mapper
        )
        # New node is the last one added (node 2)
        node_meta = builder.tables.nodes[2].metadata
        assert node_meta["source"] == "my_source"
        assert node_meta["sample_id"] == "sample_42"
        assert node_meta["ploidy_index"] == 1

    def test_mixed_ploidy_individuals(self):
        """2 diploid nodes + 1 haploid node → 2 individuals."""
        individuals = [
            {"source": "test", "sample_id": "diploid"},
            {"source": "test", "sample_id": "haploid"},
        ]
        builder = arg_builder.ArgBuilder(self._root_tables(individuals=individuals))
        results = [self._simple_match_result(1) for _ in range(3)]
        jobs = [
            helpers.make_match_job(
                haplotype_index=0,
                time=0.0,
                ploidy_index=0,
                sample_id="diploid",
                individual_id=0,
            ),
            helpers.make_match_job(
                haplotype_index=1,
                time=0.0,
                ploidy_index=1,
                sample_id="diploid",
                individual_id=0,
            ),
            helpers.make_match_job(
                haplotype_index=2,
                time=0.0,
                ploidy_index=0,
                sample_id="haploid",
                individual_id=1,
            ),
        ]
        builder.add_group(
            paired_results=list(zip(jobs, results)),
            allele_mapper=self.allele_mapper,
        )
        assert len(builder.tables.individuals) == 2
        node_counts = sorted(
            len(ind.nodes) for ind in builder.tree_sequence().individuals()
        )
        assert node_counts == [1, 2]

    def test_individuals_across_sources(self):
        """Same sample_id in different sources → 2 separate individuals."""
        individuals = [
            {"source": "src_a", "sample_id": "s0"},
            {"source": "src_b", "sample_id": "s0"},
        ]
        builder = arg_builder.ArgBuilder(self._root_tables(individuals=individuals))
        results = [self._simple_match_result(1) for _ in range(2)]
        jobs = [
            helpers.make_match_job(
                haplotype_index=0,
                time=0.0,
                source="src_a",
                sample_id="s0",
                individual_id=0,
            ),
            helpers.make_match_job(
                haplotype_index=1,
                time=0.0,
                source="src_b",
                sample_id="s0",
                individual_id=1,
            ),
        ]
        builder.add_group(
            paired_results=list(zip(jobs, results)),
            allele_mapper=self.allele_mapper,
        )
        assert len(builder.tables.individuals) == 2

    def test_individual_metadata(self):
        """Each individual carries source and sample_id in its metadata."""
        individuals = [{"source": "my_src", "sample_id": "sam1"}]
        builder = arg_builder.ArgBuilder(self._root_tables(individuals=individuals))
        r = self._simple_match_result(1)
        job = helpers.make_match_job(
            haplotype_index=0,
            time=0.0,
            source="my_src",
            sample_id="sam1",
            individual_id=0,
        )
        builder.add_group(paired_results=[(job, r)], allele_mapper=self.allele_mapper)
        assert len(builder.tables.individuals) == 1
        ind_meta = builder.tables.individuals[0].metadata
        assert ind_meta["source"] == "my_src"
        assert ind_meta["sample_id"] == "sam1"

    def test_node_order_by_haplotype_index(self):
        """Nodes within an individual are ordered by haplotype_index."""
        individuals = [{"source": "test", "sample_id": "s0"}]
        builder = arg_builder.ArgBuilder(self._root_tables(individuals=individuals))
        results = [self._simple_match_result(1) for _ in range(2)]
        # Pass jobs in reverse haplotype_index order
        jobs = [
            helpers.make_match_job(
                haplotype_index=5,
                time=0.0,
                ploidy_index=1,
                sample_id="s0",
                individual_id=0,
            ),
            helpers.make_match_job(
                haplotype_index=3,
                time=0.0,
                ploidy_index=0,
                sample_id="s0",
                individual_id=0,
            ),
        ]
        builder.add_group(
            paired_results=list(zip(jobs, results)),
            allele_mapper=self.allele_mapper,
        )
        assert len(builder.tables.individuals) == 1
        ind = builder.tree_sequence().individual(0)
        # Node added from haplotype_index=3 should come before haplotype_index=5
        assert len(ind.nodes) == 2
        # The node with ploidy_index=0 (haplotype_index=3) should be first
        n0_meta = builder.tables.nodes[ind.nodes[0]].metadata
        n1_meta = builder.tables.nodes[ind.nodes[1]].metadata
        assert n0_meta["ploidy_index"] == 0
        assert n1_meta["ploidy_index"] == 1
