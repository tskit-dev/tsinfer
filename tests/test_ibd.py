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
"""Tests for the IBD-based greedy algorithm for sample matching,
including for the selection of ancestors with a focal mutation
that samples' carry (referred to as 'focal ancestors')."""

from __future__ import annotations

import dataclasses

import helpers
import numpy as np
import pytest
import tskit

from tsinfer import ancestors, arg_ops, config, ibd, pipeline, vcz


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
    n = len(positions)
    samples = helpers.make_sample_vcz(
        calls[:, :, None], positions, np.tile(["A", "T"], (n, 1)), np.full(n, "A"), 1000
    )
    state = config.AncestralState(path=samples, field="variant_ancestral_allele")
    anc = config.AncestorsConfig(
        name="anc", path=None, sources=["samples"], max_gap_length=100
    )
    source = config.Source(name="samples", path=samples)
    anc.path = ancestors.infer_ancestors(source, anc, state)
    # The younger ancestor (seeded at site 2) copies T at sites 0 and 4 from the same
    # older ancestor. Switching is expensive, so it gains T at site 1 by mutation.
    params = config.MatchSourceConfig(
        node_flags=0, create_individuals=False, recombination=1e-8, mismatch=0.01
    )
    cfg = config.Config(
        sources={
            "anc": config.Source(name="anc", path=anc.path, sample_time="sample_time")
        },
        ancestors=[anc],
        ancestral_state=state,
        match=config.MatchConfig(sources={"anc": params}, output=None),
    )
    ts = pipeline.match(cfg, path_compression=True)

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


class TestFocalAncestors:
    @pytest.fixture
    def mapper(self, reference):
        n = reference.ts.num_sites
        return vcz.AlleleMapper(n, [["A", "T"]] * n)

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


class TestSampleMatching:
    @pytest.fixture(scope="class")
    @classmethod
    def query_reader(cls, reference):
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
            schedule=[("query", f"sample_{i}", p) for i in range(2) for p in range(2)],
        )
        try:
            yield reader
        finally:
            reader.shutdown()

    def test_unknown_seed_allele(self, reference, query_reader):
        # Including the common sites requires alleles missing from this panel.
        with pytest.raises(ValueError, match="Focal allele T .* is absent"):
            ibd.load_focal_ancestors(reference.ts, query_reader.allele_mapper, 0.5)

    def test_diploid_queries(self, reference, query_reader):
        eligible = ibd.load_focal_ancestors(
            reference.ts, query_reader.allele_mapper, 0.25
        )
        expected_seeds = [
            [2],  # Sample 0 carries C at site 5 on its first haplotype
            [5],  # Its second haplotype has T at 3 but is missing site 2
            [2, 5],  # Sample 1 carries both seeds on its first haplotype
            [],  # Neither on its second
        ]
        for i, sites in enumerate(expected_seeds):
            job = config.MatchJob(
                haplotype_index=i,
                source="query",
                sample_id=f"sample_{i // 2}",
                ploidy_index=i % 2,
                time=0,
                start_position=0,
                end_position=1000,
                group=0,
            )
            h = query_reader.read_haplotype(job)
            active = ibd.select_active_ancestors(eligible, h)
            reference.assert_selection(active, sites)
