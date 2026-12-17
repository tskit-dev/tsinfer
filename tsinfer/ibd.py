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
import operator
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


def _active_rows(focal, h):
    return np.flatnonzero(h[focal.seed_sites] == focal.seed_allele_codes)


def select_active_ancestors(
    eligible_ancestors: FocalAncestors,
    h: np.ndarray,
) -> ActiveAncestors:
    """Select seeds (leftmost focal sites) carried by a given sample."""
    active = _active_rows(eligible_ancestors, h)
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
    interval_ends: np.ndarray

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
    positions = ts.sites_position
    interval_ends = np.empty(0, dtype=np.int32)
    if ts.num_sites > 0:
        intervals = np.asarray(ts.metadata["sequence_intervals"]).reshape(-1, 2)
        interval_ends = np.searchsorted(positions, intervals[:, 1], side="left").astype(
            np.int32
        )
    interval_ends.flags.writeable = False
    n = len(focal.node_ids)
    offsets = np.zeros(n + 1, dtype=np.int64)
    if n == 0:
        start = np.empty(0, dtype=np.int32)
        end = np.empty(0, dtype=np.int32)
        _create_scratch(path, 0)
        calls = np.empty(0, dtype=np.int8)
        calls.flags.writeable = False
    else:
        mutation_sites = ts.mutations_site
        mutation_nodes = ts.mutations_node
        node_row = np.full(ts.num_nodes, _UNSELECTED, dtype=np.int64)
        node_row[focal.node_ids] = np.arange(n)
        left, right = _get_ancestor_spans(
            ts.edges_left, ts.edges_right, ts.edges_child, node_row, n
        )
        start = np.searchsorted(positions, left).astype(np.int32)
        end = np.searchsorted(positions, right).astype(np.int32)
        seeds = focal.seed_sites
        invalid = np.flatnonzero((seeds < start) | (seeds >= end))
        if invalid.size > 0:
            node = focal.node_ids[invalid[0]]
            raise ValueError(f"Invalid incoming span for node {node}")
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
    return FocalReference(focal, start, end, offsets, calls, interval_ends)


@dataclasses.dataclass(frozen=True)
class FocalRegion:
    """A retained half-open site interval and its endpoint parents."""

    left: int
    right: int
    first_parent: int
    last_parent: int


@dataclasses.dataclass(frozen=True)
class FocalPath:
    """Ordered parent runs grouped by region, with gaps left unassigned."""

    left: np.ndarray
    right: np.ndarray
    parent: np.ndarray
    region_offsets: np.ndarray

    @property
    def num_regions(self) -> int:
        return len(self.region_offsets) - 1

    def region(self, i: int) -> FocalRegion:
        if not 0 <= i < self.num_regions:
            raise IndexError(i)
        a = self.region_offsets[i]
        b = self.region_offsets[i + 1] - 1
        return FocalRegion(
            int(self.left[a]),
            int(self.right[b]),
            int(self.parent[a]),
            int(self.parent[b]),
        )

    def parent_at(self, site: int) -> int:
        i = np.searchsorted(self.right, site, side="right")
        if i == len(self.right) or self.left[i] > site:
            return tskit.NULL
        return int(self.parent[i])


@numba.njit(nogil=True)
def _extend_seeds(h, rows, seed_sites, start, end, offsets, calls, left, right):
    # An active seed guarantees a call. Only internal missing sites are wildcards.
    query_start = 0
    query_end = len(h)
    while h[query_start] < 0:
        query_start += 1
    while h[query_end - 1] < 0:
        query_end -= 1
    for i, row in enumerate(rows):
        seed = seed_sites[row]
        lower = max(start[row], query_start)
        upper = min(end[row], query_end)
        base = offsets[row] - start[row]
        lo = seed
        hi = seed + 1
        while lo > lower:
            site = lo - 1
            if h[site] >= 0 and h[site] != calls[base + site]:
                break
            lo = site
        while hi < upper:
            if h[hi] >= 0 and h[hi] != calls[base + hi]:
                break
            hi += 1
        left[i] = lo
        right[i] = hi


@numba.njit(nogil=True)
def _cover_regions(
    left,
    right,
    node_ids,
    order,
    interval_ends,
    min_region_size,
    out_left,
    out_right,
    out_parent,
    region_offsets,
):
    scan = 0
    written = 0
    num_regions = 0
    interval = 0
    region_offsets[0] = 0
    while scan < len(order):
        first = left[order[scan]]
        while interval_ends[interval] <= first:
            interval += 1
        stop = interval_ends[interval]
        cursor = first
        while True:
            reach = cursor
            best = -1
            # Consume even contained candidates up to the interval boundary.
            # None can extend beyond the furthest reach chosen here.
            while scan < len(order):
                i = order[scan]
                if left[i] > cursor or left[i] >= stop:
                    break
                if right[i] > reach:
                    reach = right[i]
                    best = i
                scan += 1
            if best == -1:
                break
            out_left[written] = cursor
            out_right[written] = reach
            out_parent[written] = node_ids[best]
            written += 1
            cursor = reach
        if cursor - first >= min_region_size:
            num_regions += 1
            region_offsets[num_regions] = written
        else:
            written = region_offsets[num_regions]
    return num_regions


def _readonly_prefix(array, length):
    result = array[:length].copy()
    result.flags.writeable = False
    return result


def find_focal_path(
    ref: FocalReference, h: np.ndarray, *, min_region_size: int
) -> FocalPath:
    """Cover exact seed extensions on the full reference site axis.

    Keep touching extensions together within each inference interval. Apply
    the minimum in sites to each whole region, including internal missing calls.
    """
    min_region_size = operator.index(min_region_size)
    if min_region_size < 0:
        raise ValueError("min_region_size must be nonnegative")
    rows = _active_rows(ref.focal, h)
    n = len(rows)
    if n == 0:
        empty = np.empty(0, dtype=np.int32)
        offsets = np.zeros(1, dtype=np.int64)
        empty.flags.writeable = False
        offsets.flags.writeable = False
        return FocalPath(empty, empty, empty, offsets)

    left = np.empty(n, dtype=np.int32)
    right = np.empty_like(left)
    _extend_seeds(
        h,
        rows,
        ref.focal.seed_sites,
        ref.start,
        ref.end,
        ref.offsets,
        ref.calls,
        left,
        right,
    )
    # Strictly increasing reach breaks ties by earlier start, then lower node ID.
    order = np.argsort(left, kind="stable")
    node_ids = ref.focal.node_ids[rows]
    out_left = np.empty_like(left)
    out_right = np.empty_like(left)
    out_parent = np.empty_like(left)
    region_offsets = np.empty(n + 1, dtype=np.int64)
    num_regions = _cover_regions(
        left,
        right,
        node_ids,
        order,
        ref.interval_ends,
        min_region_size,
        out_left,
        out_right,
        out_parent,
        region_offsets,
    )
    written = region_offsets[num_regions]
    return FocalPath(
        _readonly_prefix(out_left, written),
        _readonly_prefix(out_right, written),
        _readonly_prefix(out_parent, written),
        _readonly_prefix(region_offsets, num_regions + 1),
    )
