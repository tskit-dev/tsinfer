"""Experimental placement of copying switches before post-processing."""

import collections
import dataclasses

import numpy as np
import tskit

from . import arg_builder


@dataclasses.dataclass
class _Switch:
    previous: int
    edge: int
    called: int
    lower: int
    upper: int


def _switches(ts, extend):
    edges = ts.tables.edges
    if edges.metadata_schema != arg_builder.EDGE_METADATA_SCHEMA:
        raise ValueError("Expected raw match output with breakpoint bounds")
    positions = ts.sites_position
    left = ts.edges_left
    right = ts.edges_right
    starts = np.searchsorted(positions, left)
    stops = np.searchsorted(positions, right)
    bounds = edges.metadata.view("<i4").reshape(-1, 2)
    limits = np.searchsorted(positions, bounds)
    order = np.lexsort((left, ts.edges_child))
    switches = []
    for a, b in zip(order[:-1], order[1:]):
        if ts.edges_child[a] != ts.edges_child[b] or right[a] != left[b]:
            continue
        if ts.edges_parent[a] == ts.edges_parent[b]:
            continue
        j = starts[b]
        if starts[a] == j or j == stops[b] or positions[j] != left[b]:
            continue
        # Reserve one central marker per run. Adjacent switches can then
        # move independently without reversing order or deleting a run.
        lo = (starts[a] + j - 1) // 2 + 1
        hi = (j + stops[b] - 1) // 2
        if not extend:
            lo = max(lo, limits[b, 0])
            hi = min(hi, limits[b, 1])
        switches.append(_Switch(a, b, j, lo, hi))
    return switches


def _restrict(ts, switches):
    # Even a likelihood tie can cross a mismatch at a missing observation.
    # Require identical inherited alleles, including for ancestral paths.
    pending = collections.defaultdict(list)
    for switch in switches:
        if switch.lower < switch.upper:
            pending[switch.lower].append(switch)
    if not pending:
        return
    parents = ts.edges_parent
    tree = tskit.Tree(ts)
    variant = tskit.Variant(
        ts, samples=np.arange(ts.num_nodes, dtype=np.int32), isolated_as_missing=False
    )
    active = []
    for j, position in enumerate(ts.sites_position):
        active.extend(pending.pop(j, ()))
        if not active:
            continue
        tree.seek(position)
        variant.decode(j)
        alleles = variant.genotypes
        keep = []
        for switch in active:
            u = parents[switch.previous]
            v = parents[switch.edge]
            if (
                tree.parent(u) == tskit.NULL
                or tree.parent(v) == tskit.NULL
                or alleles[u] != alleles[v]
            ):
                if j < switch.called:
                    switch.lower = j + 1
                else:
                    switch.upper = j
            if switch.upper > j + 1:
                keep.append(switch)
        active = keep


def _shared(switches):
    # In left-end order, close a group when the next interval misses
    # its common intersection. The earliest right end forces a separate
    # point for every such group, so this uses a minimum number of sites.
    ordered = sorted(switches, key=lambda s: s.lower)
    start = 0
    while start < len(ordered):
        hi = ordered[start].upper
        end = start + 1
        while end < len(ordered) and ordered[end].lower <= hi:
            hi = min(hi, ordered[end].upper)
            end += 1
        lo = ordered[end - 1].lower
        group = ordered[start:end]
        median = sorted(s.called for s in group)[len(group) // 2]
        site = max(lo, min(median, hi))
        for switch in group:
            yield switch, site
        start = end


def resolve_breakpoints(ts, *, strategy="shared", extend=False):
    """Place switches in an unsimplified match result on a single interval.

    Use before post_process. By default respect the inclusive bounds
    recorded by matching. With extend=True use allele agreement alone,
    which can change the map likelihood. The 'shared' strategy groups
    overlapping intervals across paths, 'pair' requires the same unordered
    parent pair, and 'middle' uses independent marker midpoints.

    Returns a tree sequence. If edges move, pin the output bounds to the
    selected positions. This experimental pass does not refit paths.
    """
    switches = _switches(ts, extend)
    _restrict(ts, switches)
    if strategy == "middle":
        placements = ((s, (s.lower + s.upper) // 2) for s in switches)
    elif strategy in ("pair", "shared"):
        groups = collections.defaultdict(list)
        for s in switches:
            key = ()
            if strategy == "pair":
                key = tuple(
                    sorted((ts.edges_parent[s.previous], ts.edges_parent[s.edge]))
                )
            groups[key].append(s)
        placements = (pair for group in groups.values() for pair in _shared(group))
    else:
        raise ValueError("Unknown breakpoint strategy")
    left = ts.edges_left.copy()
    right = ts.edges_right.copy()
    for switch, j in placements:
        left[switch.edge] = ts.sites_position[j]
        right[switch.previous] = ts.sites_position[j]
    if np.array_equal(left, ts.edges_left):
        return ts
    tables = ts.dump_tables()
    tables.edges.left = left
    tables.edges.right = right
    tables.edges.drop_metadata()
    tables.edges.metadata_schema = tskit.MetadataSchema(None)
    arg_builder.initialise_edge_metadata(tables.edges)
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()
