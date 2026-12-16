#
# Copyright (C) 2018-2026 University of Oxford
#
# This file is part of tsinfer.
#
# tsinfer is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# tsinfer is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with tsinfer.  If not, see <http://www.gnu.org/licenses/>.
"""Tests for focal ancestor selection and reconstruction of matched calls."""

from __future__ import annotations

import contextlib
import dataclasses

import helpers
import msprime
import numpy as np
import pytest
import tskit

from tsinfer import ancestors, arg_ops, config, ibd, pipeline, vcz


def _oracle_focal_haplotypes(ts, focal, mapper):
    nodes = focal.node_ids
    calls = np.full((len(nodes), ts.num_sites), -1, dtype=np.int8)
    variant = tskit.Variant(ts, samples=nodes, isolated_as_missing=False)
    for s, position in enumerate(ts.sites_position):
        variant.decode(s)
        tree = ts.at(position)
        for row, node in enumerate(nodes):
            if tree.parent(node) != tskit.NULL:
                allele = variant.alleles[variant.genotypes[row]]
                code = mapper.lookup(s, allele)
                assert code >= 0
                calls[row, s] = code
    return calls


@dataclasses.dataclass
class Reference:
    ts: tskit.TreeSequence
    node_by_seed: dict[int, int]

    def assert_selection(self, actual, sites):
        seeds = sorted(sites, key=self.node_by_seed.__getitem__)
        nodes = [self.node_by_seed[site] for site in seeds]
        np.testing.assert_array_equal(actual.node_ids, nodes)
        np.testing.assert_array_equal(actual.seed_sites, seeds)


@pytest.fixture(scope="module")
def reference():
    # Columns are haplotypes. Sites 2 and 3 share a singleton carrier.
    # Derived alleles are T, ancestral alleles are A
    calls = np.array(
        [
            [1, 1, 0, 0],  # Site 0, frequency 1/2
            [1, 0, 1, 0],  # Site 1, frequency 1/2, different ancestor
            [1, 0, 0, 0],  # Site 2, frequency 1/4, seed
            [1, 0, 0, 0],  # Site 3, same ancestor as site 2
            [1, 1, 0, 0],  # Site 4, second focal site of the ancestor seeded at 0
            [0, 1, 0, 0],  # Site 5, frequency 1/4, seed in a separate interval
        ],
        dtype=np.int8,
    )
    positions = np.array([100, 110, 120, 130, 140, 800])
    # The younger ancestor (seeded at site 2) copies T at sites 0 and 4 from the same
    # older ancestor. Switching is expensive, so it gains T at site 1 by mutation.
    return _match_reference(
        calls, positions, length=1000, gap=100, recombination=1e-8, compression=True
    )


def _match_reference(calls, positions, length, gap, recombination, compression):
    n = len(positions)
    samples = helpers.make_sample_vcz(
        calls[:, :, None],
        positions,
        np.tile(["A", "T"], (n, 1)),
        np.full(n, "A"),
        length,
    )
    state = config.AncestralState(path=samples, field="variant_ancestral_allele")
    anc = config.AncestorsConfig(
        name="anc", path=None, sources=["samples"], max_gap_length=gap
    )
    source = config.Source(name="samples", path=samples)
    anc.path = ancestors.infer_ancestors(source, anc, state)
    params = config.MatchSourceConfig(
        node_flags=0,
        create_individuals=False,
        recombination=recombination,
        mismatch=0.01,
    )
    cfg = config.Config(
        sources={
            "anc": config.Source(name="anc", path=anc.path, sample_time="sample_time")
        },
        ancestors=[anc],
        ancestral_state=state,
        match=config.MatchConfig(sources={"anc": params}, output=None),
    )
    ts = pipeline.match(cfg, path_compression=compression)

    # Get the expected assignments from the builder, independently of mutations.
    seeds = np.searchsorted(positions, anc.path["sample_focal_positions"][:, 0])
    seed_by_id = dict(zip(anc.path["sample_id"][:], seeds))
    return Reference(
        ts,
        {
            seed_by_id[node.metadata["sample_id"]]: node.id
            for node in ts.nodes()
            if node.metadata.get("source") == "anc"
        },
    )


@pytest.fixture
def mapper(reference):
    n = reference.ts.num_sites
    return vcz.AlleleMapper(n, [["A", "T"]] * n)


class TestFocalAncestors:
    """Check seed choice and frequency filtering for focal ancestors."""

    def test_leftmost_seed_in_compressed_tree(self, reference, mapper):
        ts = reference.ts
        assert np.any(arg_ops.is_pc_ancestor(ts.nodes_flags))
        # Site 3 is focal too, but site 2 already represents that ancestor.
        actual = ibd.load_focal_ancestors(ts, mapper, cutoff=0.5)
        reference.assert_selection(actual, [0, 1, 2, 5])

    def test_cutoff_excludes_recurrent_site(self, reference, mapper):
        ts = reference.ts
        # The younger ancestor (seeded at 2) copies the alleles at 0 and 4 and gains a
        # mutation at 1. Its seed stays at 2 when the older nodes are excluded.
        node = reference.node_by_seed[2]
        assert ts.at(ts.sites_position[1]).parent(node) == reference.node_by_seed[0]
        np.testing.assert_array_equal(
            ts.mutations_site[ts.mutations_node == node], [1, 2, 3]
        )
        actual = ibd.load_focal_ancestors(ts, mapper, cutoff=0.25)
        reference.assert_selection(actual, [2, 5])

    def test_empty_frequency_selection(self, reference, mapper):
        ts = reference.ts
        eligible = ibd.load_focal_ancestors(ts, mapper, cutoff=0.05)
        reference.assert_selection(eligible, [])
        active = ibd.select_active_ancestors(
            eligible, np.ones(ts.num_sites, dtype=np.int8)
        )
        reference.assert_selection(active, [])


@pytest.fixture
def jobs():
    return [
        config.MatchJob(
            haplotype_index=i,
            source="query",
            sample_id=f"sample_{i // 2}",
            ploidy_index=i % 2,
            time=0,
            start_position=0,
            end_position=1000,
            group=0,
        )
        for i in range(4)
    ]


@contextlib.contextmanager
def _query_reader(reference, jobs, reference_alleles=None):
    # Each pair is one diploid. The panel contains the three rare sites.
    ts = reference.ts
    sites = [2, 3, 5]
    calls = np.array(
        [
            [[1, -1], [1, 0]],  # Site 2, seed, T = 1
            [[0, 1], [1, 0]],  # Site 3, second focal site of the same ancestor
            [[1, 2], [2, 0]],  # Site 5, seed, C = 1 and T = 2
        ],
        dtype=np.int8,
    )
    store = helpers.make_sample_vcz(
        calls,
        ts.sites_position[sites],
        np.array([["A", "T", ""], ["A", "T", ""], ["A", "C", "T"]]),
        ts.sites_ancestral_state[sites],
        sequence_length=int(ts.sequence_length),
    )
    source = config.Source(name="query", path=store)
    resolved = vcz.resolve_sources([source], None, None)
    reader = vcz.HaplotypeReader(
        {"query": resolved.sources[0]},
        ts.sites_position,
        ts.sites_ancestral_state,
        schedule=[(job.source, job.sample_id, job.ploidy_index) for job in jobs],
        reference_alleles=reference_alleles,
    )
    try:
        yield reader
    finally:
        reader.shutdown()


class TestSampleMatching:
    """Check which focal alleles each haplotype of a diploid sample carries."""

    @pytest.fixture
    def query_reader(self, reference, jobs):
        with _query_reader(reference, jobs) as reader:
            yield reader

    def test_unknown_seed_allele(self, reference, query_reader):
        # Including the common sites requires alleles missing from this panel.
        with pytest.raises(ValueError, match="Focal allele T .* is absent"):
            ibd.load_focal_ancestors(reference.ts, query_reader.allele_mapper, 0.5)

    def test_diploid_queries(self, reference, query_reader, jobs):
        eligible = ibd.load_focal_ancestors(
            reference.ts, query_reader.allele_mapper, 0.25
        )
        expected_seeds = [
            [2],  # Sample 0 carries C at site 5 on its first haplotype
            [5],  # Its second haplotype has T at 3 but is missing site 2
            [2, 5],  # Sample 1 carries both seeds on its first haplotype
            [],  # Neither on its second
        ]
        for job, sites in zip(jobs, expected_seeds):
            h = query_reader.read_haplotype(job)
            active = ibd.select_active_ancestors(eligible, h)
            reference.assert_selection(active, sites)


class TestFocalUnion:
    """Check that the union retains each selected focal ancestor in node order."""

    def test_stream(self, reference):
        # Seed 5 uses a different code so a permutation of codes is visible.
        table = [["A", "T"]] * 5 + [["A", "C", "T"]]
        mapper = vcz.AlleleMapper(reference.ts.num_sites, table)
        eligible = ibd.load_focal_ancestors(reference.ts, mapper, 0.5)

        def selections():
            rare = np.array([0, 0, 1, 1, 0, 2], dtype=np.int8)
            common = np.array([1, 0, 0, 0, 1, 2], dtype=np.int8)
            for h in (rare, np.zeros_like(rare), rare, common):
                yield ibd.select_active_ancestors(eligible, h)

        needed = ibd.union_active_ancestors(eligible, selections())
        reference.assert_selection(needed, [0, 2, 5])
        np.testing.assert_array_equal(needed.seed_allele_codes, [1, 2, 1])

    def test_diploid_union(self, reference, jobs, tmp_path):
        ts = reference.ts
        sites = pipeline._match_sites(None, ts)
        with _query_reader(reference, jobs, sites.reference_alleles) as reader:
            mapper = reader.allele_mapper
            eligible = ibd.load_focal_ancestors(ts, mapper, 0.25)
            selections = (
                ibd.select_active_ancestors(eligible, reader.read_haplotype(job))
                for job in jobs
            )
            needed = ibd.union_active_ancestors(eligible, selections)
            reference.assert_selection(needed, [2, 5])
            ref = ibd.build_focal_reference(ts, mapper, needed, tmp_path / "calls")

        with _query_reader(reference, jobs, sites.reference_alleles) as reader:
            for job in jobs:
                h = reader.read_haplotype(job)
                full = ibd.select_active_ancestors(eligible, h)
                actual = ibd.select_active_ancestors(ref.focal, h)
                reference.assert_selection(actual, full.seed_sites)


class TestFocalReference:
    """Check packed haplotypes, read-only storage, and input validation."""

    @pytest.fixture
    def focal(self, reference, mapper):
        return ibd.load_focal_ancestors(reference.ts, mapper, 0.5)

    def test_all_with_empty_leading_tree(self, reference, mapper, focal, tmp_path):
        path = tmp_path / "calls"
        ref = ibd.build_focal_reference(reference.ts, mapper, focal, path)
        expected = {1: [0, 1, 0, 0, 0], 0: [1, 0, 0, 0, 1], 2: [1] * 5, 5: [1]}
        for seed, calls in expected.items():
            row = np.searchsorted(focal.node_ids, reference.node_by_seed[seed])
            span = (5, 6) if seed == 5 else (0, 5)
            assert (ref.start[row], ref.end[row]) == span
            np.testing.assert_array_equal(ref.haplotype(row), calls)
        assert path.stat().st_size == 16

    def test_subset(self, reference, mapper, focal, tmp_path):
        active = ibd.select_active_ancestors(focal, np.array([0, 0, 1, 1, 0, 1]))
        needed = ibd.union_active_ancestors(focal, [active])
        path = tmp_path / "calls"
        ref = ibd.build_focal_reference(reference.ts, mapper, needed, path)
        np.testing.assert_array_equal(ref.offsets, [0, 1, 6])
        assert path.read_bytes() == bytes([1] * 6)
        for array in (
            needed.node_ids,
            needed.seed_sites,
            needed.seed_allele_codes,
            ref.start,
            ref.end,
            ref.offsets,
            ref.calls,
        ):
            assert not array.flags.writeable
        assert isinstance(ref.calls, np.memmap)
        for row in range(2):
            h = ref.haplotype(row)
            assert np.shares_memory(h, ref.calls)
            assert h.flags.c_contiguous
        np.testing.assert_array_equal(ref.haplotype(1), [1] * 5)

    def test_empty_union(self, reference, mapper, focal, tmp_path):
        empty = ibd.union_active_ancestors(focal, iter(()))
        reference.assert_selection(empty, [])
        assert empty.seed_allele_codes.size == 0
        path = tmp_path / "calls"
        ref = ibd.build_focal_reference(reference.ts, mapper, empty, path)
        np.testing.assert_array_equal(ref.offsets, [0])
        assert path.read_bytes() == b""
        assert ref.calls.size == 0
        assert not ref.calls.flags.writeable

    def test_existing_path(self, reference, mapper, focal, tmp_path):
        path = tmp_path / "calls"
        path.write_bytes(b"existing")
        with pytest.raises(FileExistsError):
            ibd.build_focal_reference(reference.ts, mapper, focal, path)
        assert path.read_bytes() == b"existing"

    @pytest.mark.parametrize(
        ("site", "alleles", "error"),
        [(0, ["C", "T"], "Ancestral"), (3, ["A"], "Allele T at reference site 3")],
    )
    def test_invalid_mapper(self, reference, site, alleles, error, tmp_path):
        ts = reference.ts
        table = [["A", "T"]] * ts.num_sites
        table[site] = alleles
        mapper = vcz.AlleleMapper(ts.num_sites, table)
        focal = ibd.load_focal_ancestors(ts, mapper, 0.5)
        path = tmp_path / "calls"
        with pytest.raises(ValueError, match=error):
            ibd.build_focal_reference(ts, mapper, focal, path)
        assert not path.exists()

    @pytest.mark.parametrize(
        ("left", "right", "error"),
        [
            pytest.param(130, 800, "Invalid incoming span", id="seed-excluded"),
            pytest.param(0, 1000, "Invalid incoming span", id="cross-interval"),
            pytest.param(120, 800, "Mutation", id="recurrent-outside-span"),
        ],
    )
    def test_invalid_support(
        self, reference, mapper, focal, tmp_path, left, right, error
    ):
        # The focal ancestor seeded at site 2 also has a recurrent mutation at site 1.
        tables = reference.ts.dump_tables()
        node = reference.node_by_seed[2]
        edge = np.flatnonzero(tables.edges.child == node)[0]
        tables.edges[edge] = tables.edges[edge].replace(left=left, right=right)
        tables.build_index()
        ts = tables.tree_sequence()
        path = tmp_path / "calls"
        with pytest.raises(ValueError, match=f"{error} .*node {node}"):
            ibd.build_focal_reference(ts, mapper, focal, path)
        assert not path.exists()

    def test_uncontained_seed(self, reference, mapper, focal, tmp_path):
        tables = reference.ts.dump_tables()
        tables.metadata = {"sequence_intervals": [[100, 141]]}
        path = tmp_path / "calls"
        with pytest.raises(
            ValueError, match=f"Seed for node {reference.node_by_seed[5]}"
        ):
            ibd.build_focal_reference(tables.tree_sequence(), mapper, focal, path)
        assert not path.exists()


def _assert_packed_rows(ref, eligible, oracle, path):
    expected = []
    for row, node in enumerate(ref.focal.node_ids):
        calls = oracle[np.searchsorted(eligible.node_ids, node)]
        sites = np.flatnonzero(calls >= 0)
        np.testing.assert_array_equal(sites, np.arange(ref.start[row], ref.end[row]))
        expected.append(calls[sites])
        np.testing.assert_array_equal(ref.haplotype(row), calls[sites])
        seed = ref.focal.seed_sites[row]
        assert calls[seed] == ref.focal.seed_allele_codes[row]
    assert path.read_bytes() == np.concatenate(expected).tobytes()


class TestTreePacking:
    """Check that packing handles tree breakpoints and nested mutations."""

    @pytest.fixture
    def ts(self):
        tables = tskit.TableCollection(6)
        tables.metadata_schema = tskit.MetadataSchema.permissive_json()
        tables.metadata = {"sequence_intervals": [[0, 6]]}
        leaf, parent, sibling, middle, root = [
            tables.nodes.add_row(time=t) for t in (0.1, 0.8, 0.6, 0.4, 2)
        ]
        # The middle node appears at 2, then gains the leaf at 3.
        # Trees [2, 3) and [5, 6) have no mutations.
        tables.edges.add_row(0, 6, root, parent)
        tables.edges.add_row(0, 6, root, sibling)
        tables.edges.add_row(1, 3, sibling, leaf)
        tables.edges.add_row(2, 5, parent, middle)
        tables.edges.add_row(3, 5, middle, leaf)
        for site in range(6):
            tables.sites.add_row(site, "A")
        tables.mutations.add_row(0, parent, "T")
        tables.mutations.add_row(1, leaf, "T")
        change = tables.mutations.add_row(3, parent, "T")
        tables.mutations.add_row(3, leaf, "A", parent=change)
        tables.mutations.add_row(3, sibling, "C")
        tables.mutations.add_row(4, sibling, "T")
        tables.sort()
        return tables.tree_sequence()

    def test_breakpoint(self, ts, tmp_path):
        mapper = vcz.AlleleMapper(ts.num_sites, [["A", "C", "T"]] * ts.num_sites)
        eligible = ibd.load_focal_ancestors(ts, mapper, 1)
        oracle = _oracle_focal_haplotypes(ts, eligible, mapper)
        path = tmp_path / "all"
        ref = ibd.build_focal_reference(ts, mapper, eligible, path)
        # At 3 the leaf switches into the T subtree but reverts to A.
        states = [ref.haplotype(i)[3 - start] for i, start in enumerate(ref.start)]
        assert states == [0, 2, 1]
        _assert_packed_rows(ref, eligible, oracle, path)

        subset = ibd.load_focal_ancestors(ts, mapper, 0.1)
        path = tmp_path / "leaf"
        ref = ibd.build_focal_reference(ts, mapper, subset, path)
        assert ref.start[0] == 1  # write offset -1
        assert ref.calls[0] == 2
        _assert_packed_rows(ref, eligible, oracle, path)


class TestFocalReferenceVsPythonOracle:
    """Compare packed haplotypes with site-by-site decoding of inferred ancestors."""

    @pytest.mark.parametrize("compression", [False, True])
    def test_simulated(self, compression, tmp_path):
        genealogy = msprime.sim_ancestry(
            12, sequence_length=1000, recombination_rate=0.004, random_seed=11
        )
        samples = msprime.sim_mutations(
            genealogy, rate=0.01, model=msprime.BinaryMutationModel(), random_seed=12
        )
        calls = samples.genotype_matrix()
        polymorphic = np.ptp(calls, axis=1) > 0
        positions = samples.sites_position[polymorphic].astype(int) + 10
        positions[len(positions) // 2 :] += 1000
        reference = _match_reference(
            calls[polymorphic],
            positions,
            length=2100,
            gap=200,
            recombination=1e-5,
            compression=compression,
        )
        ts = reference.ts
        assert len(ts.metadata["sequence_intervals"]) == 2
        assert np.any(arg_ops.is_pc_ancestor(ts.nodes_flags)) == compression
        mapper = vcz.AlleleMapper(ts.num_sites, [["A", "C", "T"]] * ts.num_sites)
        eligible = ibd.load_focal_ancestors(ts, mapper, 1)
        oracle = _oracle_focal_haplotypes(ts, eligible, mapper)
        subset = ibd.load_focal_ancestors(ts, mapper, 0.25)
        assert 0 < len(subset.node_ids) < len(eligible.node_ids)
        for name, focal in [("all", eligible), ("subset", subset)]:
            path = tmp_path / name
            ref = ibd.build_focal_reference(ts, mapper, focal, path)
            _assert_packed_rows(ref, eligible, oracle, path)
