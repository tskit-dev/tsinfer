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
"""
Select focal ancestors for sample matching and reconstruct their haplotypes.

The reference must be the complete raw, ancestor-only tree sequence from
matching all inferred ancestors at all inference sites with one ancestor source
and using sample_time as node time. Load it after the last ancestor group and
before inserting samples. Path compression preserves mutation assignments.
Partial checkpoints, arbitrary external references and post-processed trees
are outside this contract.

The ancestor builder forces focal alleles to be derived and only permits
derived consensus calls at sites strictly older than the ancestor. Consequently,
each site's focal ancestor is its oldest mutation-bearing node, even when
mutation times are unknown or younger mutations recur at the site.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Iterable

import numba
import numpy as np
import tskit

from . import vcz

# Use a distinct sentinel because tskit.NULL (-1) is a valid write offset.
_UNSELECTED = np.iinfo(np.int64).min


@dataclasses.dataclass(frozen=True)
class FocalAncestors:
    """Frequency-filtered ancestors and their encoded seeds (focal sites),
    ordered by node ID."""

    node_ids: np.ndarray
    seed_sites: np.ndarray
    seed_allele_codes: np.ndarray


@dataclasses.dataclass(frozen=True)
class ActiveAncestors:
    """Focal ancestors whose seed allele a sample haplotype carries."""

    node_ids: np.ndarray
    seed_sites: np.ndarray


def load_focal_ancestors(
    ts: tskit.TreeSequence,
    allele_mapper: vcz.AlleleMapper,
    cutoff: float,
) -> FocalAncestors:
    """Load one seed per focal ancestor with frequency at most cutoff.

    The cutoff is in [0, 1]. The mapper must use the reference site axis and
    include the reference alleles. Seed sites are zero-based reference site IDs.
    """
    mutation_nodes = ts.mutations_node
    mutation_sites = ts.mutations_site
    mutation_node_times = ts.nodes_time[mutation_nodes]
    oldest_time_by_site = np.full(ts.num_sites, -np.inf)
    np.maximum.at(oldest_time_by_site, mutation_sites, mutation_node_times)
    # Apply the cutoff only after finding the oldest mutation at each site.
    # Otherwise a younger recurrent mutation could become a false seed.
    focal = mutation_node_times == oldest_time_by_site[mutation_sites]
    focal_mutations = np.flatnonzero(focal & (mutation_node_times <= cutoff))

    # Mutation rows are ordered by site, so the first focal row is the leftmost.
    focal_nodes = mutation_nodes[focal_mutations]
    node_ids, first_focal_indices = np.unique(focal_nodes, return_index=True)
    seed_mutations = focal_mutations[first_focal_indices]

    seed_sites = mutation_sites[seed_mutations]
    seed_alleles = ts.mutations_derived_state[seed_mutations]
    seed_allele_codes = allele_mapper.batch_lookup(seed_sites, seed_alleles)
    unknown = np.flatnonzero(seed_allele_codes == -1)
    if unknown.size > 0:
        index = unknown[0]
        raise ValueError(
            f"Focal allele {seed_alleles[index]!s} at reference site "
            f"{seed_sites[index]} is absent from the allele mapper"
        )

    node_ids.flags.writeable = False
    seed_sites.flags.writeable = False
    seed_allele_codes.flags.writeable = False
    return FocalAncestors(node_ids, seed_sites, seed_allele_codes)


def select_active_ancestors(
    eligible_ancestors: FocalAncestors,
    h: np.ndarray,
) -> ActiveAncestors:
    """Select seeds (leftmost focal sites) carried by a given sample."""
    calls = h[eligible_ancestors.seed_sites]
    active = calls == eligible_ancestors.seed_allele_codes
    return ActiveAncestors(
        node_ids=eligible_ancestors.node_ids[active],
        seed_sites=eligible_ancestors.seed_sites[active],
    )


def union_active_ancestors(
    eligible: FocalAncestors, selections: Iterable[ActiveAncestors]
) -> FocalAncestors:
    """Keep focal ancestors selected by any sample haplotype, in node ID order.

    Consume selections in one pass. If you read sample haplotypes to select
    ancestors, use a fresh reader schedule for sample matching.
    """
    needed = np.zeros(len(eligible.node_ids), dtype=bool)
    for active in selections:
        rows = np.searchsorted(eligible.node_ids, active.node_ids)
        needed[rows] = True
    nodes = eligible.node_ids[needed]
    sites = eligible.seed_sites[needed]
    codes = eligible.seed_allele_codes[needed]
    nodes.flags.writeable = False
    sites.flags.writeable = False
    codes.flags.writeable = False
    return FocalAncestors(nodes, sites, codes)


@dataclasses.dataclass(frozen=True)
class FocalReference:
    """Matched haplotypes of focal ancestors, each spanning sites [start, end)."""

    focal: FocalAncestors
    start: np.ndarray
    end: np.ndarray
    offsets: np.ndarray
    calls: np.ndarray

    def haplotype(self, row: int) -> np.ndarray:
        """Return a read-only view of this ancestor's calls from site start[row]."""
        return self.calls[self.offsets[row] : self.offsets[row + 1]]


@numba.njit
def _get_ancestor_spans(edges_left, edges_right, edges_child, node_row, num_ancestors):
    # Find each selected focal ancestor's genomic span from edges where it is the child.
    left = np.full(num_ancestors, np.inf)
    right = np.full(num_ancestors, -np.inf)
    for j in range(len(edges_child)):
        row = node_row[edges_child[j]]
        if row != _UNSELECTED:
            left[row] = min(left[row], edges_left[j])
            right[row] = max(right[row], edges_right[j])
    return left, right


@numba.njit
def _first_unsupported_mutation(nodes, sites, node_row, start, end):
    # Find the first mutation on a selected focal ancestor outside its matched span.
    for j in range(len(nodes)):
        row = node_row[nodes[j]]
        if row != _UNSELECTED and not start[row] <= sites[j] < end[row]:
            return j
    return -1


def _check_spans(ts, positions, focal, start, end):
    # Matching gives each ancestor contiguous incoming edges. These may
    # extend into a gap, but must not include sites from another interval.
    intervals = np.asarray(ts.metadata["sequence_intervals"])
    seeds = focal.seed_sites
    seed_positions = positions[seeds]
    index = np.searchsorted(intervals[:, 0], seed_positions, side="right") - 1
    outside = (index < 0) | (seed_positions >= intervals[index, 1])
    if np.any(outside):
        node = focal.node_ids[np.flatnonzero(outside)[0]]
        raise ValueError(f"Seed for node {node} is outside sequence intervals")
    bounds = np.searchsorted(positions, intervals)
    valid = (
        (bounds[index, 0] <= start)
        & (start <= seeds)
        & (seeds < end)
        & (end <= bounds[index, 1])
    )
    if not np.all(valid):
        node = focal.node_ids[np.flatnonzero(~valid)[0]]
        raise ValueError(f"Invalid incoming span for node {node}")


@numba.njit
def _pack_tree(
    j,
    right,
    parent,
    left_child,
    right_sib,
    positions,
    mutation_sites,
    mutation_nodes,
    codes,
    write_offset,
    calls,
):
    # Apply mutations to descendants in table order so later mutations
    # overwrite inherited alleles, including reversions to the ancestral allele.
    while j < len(mutation_sites) and positions[mutation_sites[j]] < right:
        s = mutation_sites[j]
        root = mutation_nodes[j]
        u = root
        while True:
            offset = write_offset[u]
            if offset != _UNSELECTED:
                calls[offset + s] = codes[j]
            if left_child[u] != -1:
                u = left_child[u]
            else:
                while u != root and right_sib[u] == -1:
                    u = parent[u]
                if u == root:
                    break
                u = right_sib[u]
        j += 1
    return j


def _mutation_codes(ts, allele_mapper, mutation_sites):
    if not np.array_equal(allele_mapper.ancestral_alleles(), ts.sites_ancestral_state):
        raise ValueError("Ancestral alleles differ from the reference")
    alleles = ts.mutations_derived_state
    codes = allele_mapper.batch_lookup(mutation_sites, alleles)
    unknown = np.flatnonzero(codes == -1)
    if unknown.size > 0:
        j = unknown[0]
        raise ValueError(
            f"Allele {alleles[j]!s} at reference site {mutation_sites[j]} "
            "is absent from the allele mapper"
        )
    return codes


def _create_scratch(path, size):
    # The file starts with zeros, the allele code for the ancestral state.
    with path.open("xb") as scratch:
        scratch.truncate(int(size))


def build_focal_reference(
    ts: tskit.TreeSequence,
    allele_mapper: vcz.AlleleMapper,
    focal: FocalAncestors,
    path: pathlib.Path,
) -> FocalReference:
    """Pack matched haplotypes for selected or all eligible focal ancestors.

    Use the same allele mapper for selection and packing, including all
    reference alleles. Matching may have filled in missing calls. The caller
    supplies a new scratch path and removes it after all views expire or on failure.
    """
    n = len(focal.node_ids)
    offsets = np.zeros(n + 1, dtype=np.int64)
    if n == 0:
        start = np.empty(0, dtype=np.int32)
        end = np.empty(0, dtype=np.int32)
        _create_scratch(path, 0)
        calls = np.empty(0, dtype=np.int8)
        calls.flags.writeable = False
    else:
        positions = ts.sites_position
        mutation_sites = ts.mutations_site
        mutation_nodes = ts.mutations_node
        node_row = np.full(ts.num_nodes, _UNSELECTED, dtype=np.int64)
        node_row[focal.node_ids] = np.arange(n)
        left, right = _get_ancestor_spans(
            ts.edges_left, ts.edges_right, ts.edges_child, node_row, n
        )
        start = np.searchsorted(positions, left).astype(np.int32)
        end = np.searchsorted(positions, right).astype(np.int32)
        _check_spans(ts, positions, focal, start, end)
        j = _first_unsupported_mutation(
            mutation_nodes, mutation_sites, node_row, start, end
        )
        if j != -1:
            raise ValueError(
                f"Mutation on node {mutation_nodes[j]} at site {mutation_sites[j]} "
                "is outside its incoming span"
            )
        np.cumsum(end - start, dtype=np.int64, out=offsets[1:])
        # We checked mutations on focal ancestors above. Inherited mutations
        # follow an edge covering the site, so they fall within the ancestor's span.
        write_offset = node_row
        write_offset[focal.node_ids] = offsets[:-1] - start

        codes = _mutation_codes(ts, allele_mapper, mutation_sites)
        _create_scratch(path, offsets[-1])
        writable = np.memmap(path, dtype=np.int8, mode="r+")
        j = 0
        for tree in ts.trees():
            j = _pack_tree(
                j,
                tree.interval.right,
                tree.parent_array,
                tree.left_child_array,
                tree.right_sib_array,
                positions,
                mutation_sites,
                mutation_nodes,
                codes,
                write_offset,
                writable,
            )
        assert j == len(mutation_sites)
        writable.flush()
        del writable
        calls = np.memmap(path, dtype=np.int8, mode="r")
    start.flags.writeable = False
    end.flags.writeable = False
    offsets.flags.writeable = False
    return FocalReference(focal, start, end, offsets, calls)
