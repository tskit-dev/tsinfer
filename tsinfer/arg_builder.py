"""Incremental copying paths and mutation ancestry for the matching panel."""

import bisect
import collections

import numpy as np
import tskit

from . import edge_bounds

PC_ANCESTOR_INCREMENT = 1.0 / (1 << 32)
NODE_IS_PC_ANCESTOR = 1 << 16


def is_pc_ancestor(flags):
    return (flags & NODE_IS_PC_ANCESTOR) != 0


class ArgBuilder:
    """Own one mutable table collection for the whole match.

    Tables are in export order between groups. The child index holds edge row
    IDs, not a second edge table. Immutable tree sequences are caller-owned
    exports; the builder never keeps a reference to one.
    """

    def __init__(self, tables, *, already_sorted=False):
        self.tables = tables
        edge_bounds.initialise(tables.edges)
        if not already_sorted:
            # External panels may need canonical row order and mutation parents.
            tables.sort()
            tables.build_index()
            tables.compute_mutation_parents()
        self._index_paths()
        sites = tables.mutations.site
        self._dirty_sites = set(sites[1:][sites[1:] == sites[:-1]])

    def _index_paths(self):
        edges = self.tables.edges
        child = edges.child
        self._by_child = np.lexsort((edges.left, child)).astype(np.int32)
        self._end = np.cumsum(
            np.bincount(child, minlength=len(self.tables.nodes)), dtype=np.int32
        )

    def _path(self, child):
        start = self._end[child - 1] if child else 0
        return self._by_child[start : self._end[child]]

    def tree_sequence(self):
        return self.tables.tree_sequence()

    def dump(self, path):
        if not self.tables.has_index():
            self.tables.build_index()
        self.tables.dump(path)

    def _append_path(self, child, path, panel_nodes):
        if not path:
            return
        path = sorted(path, key=lambda s: s.left)
        parents = [s.parent for s in path]
        if min(parents) < 0 or max(parents) >= panel_nodes:
            raise ValueError("Copying parent must belong to the previous panel")
        left = np.array([s.left for s in path])
        right = np.array([s.right for s in path])
        bounds = edge_bounds.coordinates(
            [(s.left_min, s.left_max, s.right, s.right) for s in path]
        )
        shared = np.flatnonzero(right[:-1] == left[1:])
        bounds[shared, 2:] = bounds[shared + 1, :2]
        self.tables.edges.append_columns(
            left=left,
            right=right,
            parent=parents,
            child=np.full(len(path), child, dtype=np.int32),
            metadata=bounds.view(np.int8).ravel(),
            metadata_offset=edge_bounds.offsets(len(path)),
        )

    def _merge_edges(self, start):
        edges = self.tables.edges
        if start == len(edges):
            return
        parent = edges.parent
        times = self.tables.nodes.time

        def block_key(p):
            return times[p], p

        # Each new child's IDs follow all old children of the same parent.
        delta = np.argsort(parent[start:], kind="stable") + start
        groups = np.split(delta, np.flatnonzero(np.diff(parent[delta])) + 1)
        groups.sort(key=lambda rows: block_key(parent[rows[0]]))
        order = np.empty(len(edges), dtype=np.int32)
        src = dest = 0
        for rows in groups:
            end = bisect.bisect_right(
                parent, block_key(parent[rows[0]]), lo=src, hi=start, key=block_key
            )
            count = end - src
            order[dest : dest + count] = np.arange(src, end, dtype=np.int32)
            dest += count
            order[dest : dest + len(rows)] = rows
            dest += len(rows)
            src = end
        order[dest:] = np.arange(src, start, dtype=np.int32)
        del groups, delta
        # Gather columns individually. Each mutable tskit column accessor
        # copies its column; avoid constructing an intermediate EdgeTable.
        edges.set_columns(
            left=edges.left[order],
            right=edges.right[order],
            parent=parent[order],
            child=edges.child[order],
            metadata=edges.metadata.reshape(-1, 16)[order].ravel(),
            metadata_offset=edge_bounds.offsets(len(edges)),
        )
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order), dtype=np.int32)
        np.take(inverse, self._by_child, out=self._by_child, mode="clip")

    def _mutations(self, data, mapper, positions):
        if not data and not self._dirty_sites:
            return
        muts = self.tables.mutations
        old_sites = muts.site
        additions = collections.defaultdict(list)
        if data:
            sites, codes, nodes = np.asarray(data).T
            states = mapper.decode_mutations(sites, codes)
            for site, node, state in zip(sites, nodes, states):
                additions[site].append(
                    muts.add_row(site=site, node=node, derived_state=state)
                )

        order = np.empty(len(muts), dtype=np.int32)
        parents = muts.parent
        nodes = muts.node
        times = muts.time
        node_times = self.tables.nodes.time
        # Only read edge columns if a new mutation has a possible ancestor.
        # Look up individual path rows lazily; avoid copying edge columns.
        edges = self.tables.edges
        dirty = set()
        src = dest = 0
        for site in sorted(self._dirty_sites | additions.keys()):
            begin, end = np.searchsorted(old_sites, [site, site + 1])
            count = begin - src
            order[dest : dest + count] = np.arange(src, begin, dtype=np.int32)
            dest += count
            ids = list(range(begin, end))
            descendants = collections.Counter()
            for m in reversed(ids):
                if parents[m] != tskit.NULL:
                    descendants[parents[m]] += descendants[m] + 1
            by_node = {nodes[m]: m for m in ids}
            for m in additions[site]:
                u = nodes[m]
                while by_node and u != tskit.NULL and u not in by_node:
                    path = self._path(u)
                    pos = positions[site]
                    j = bisect.bisect_right(path, pos, key=lambda e: edges[e].left) - 1
                    u = tskit.NULL
                    if j >= 0:
                        edge = edges[path[j]]
                        if pos < edge.right:
                            u = edge.parent
                if u in by_node:
                    parents[m] = by_node[u]
                    dirty.add(site)
                by_node[nodes[m]] = m
                ids.append(m)
            ids.sort(
                key=lambda m: (
                    -times[m] if not np.isnan(times[m]) else 0,
                    -node_times[nodes[m]],
                    -descendants[m],
                    nodes[m],
                    m,
                )
            )
            order[dest : dest + len(ids)] = ids
            dest += len(ids)
            src = end
        order[dest:] = np.arange(src, len(old_sites), dtype=np.int32)
        inverse = np.empty(len(order) + 1, dtype=np.int32)
        inverse[order] = np.arange(len(order), dtype=np.int32)
        inverse[-1] = tskit.NULL
        # Ragged state and metadata columns are reordered by tskit.
        rows = muts[order]
        columns = rows.asdict()
        del rows
        columns["parent"] = inverse[parents[order]]
        muts.set_columns(**columns)
        self._dirty_sites = dirty

    def add_group(
        self, paired_results, allele_mapper, provenance_record=None, *, positions=None
    ):
        """Append one completed group; no tree sequence is created here."""
        tables = self.tables
        n, e, m = len(tables.nodes), len(tables.edges), len(tables.mutations)
        data = []
        ends = []
        try:
            for job, result in sorted(
                paired_results, key=lambda p: p[0].haplotype_index
            ):
                child = tables.nodes.add_row(
                    time=job.time,
                    flags=job.node_flags,
                    individual=-1 if job.individual_id is None else job.individual_id,
                    population=-1 if job.population_id is None else job.population_id,
                    metadata={
                        "source": job.source,
                        "sample_id": job.sample_id,
                        "ploidy_index": job.ploidy_index,
                    },
                )
                self._append_path(child, result.path, n)
                ends.append(len(tables.edges))
                for mutation in result.mutations:
                    if positions is None:
                        positions = tables.sites.position
                    site = np.searchsorted(positions, mutation.position)
                    if site == len(positions) or positions[site] != mutation.position:
                        raise ValueError("Mutation position must be an inference site")
                    data.append((site, mutation.derived_state, child))
            self._end = np.append(self._end, np.asarray(ends, dtype=np.int32))
            if e != len(tables.edges):
                self._by_child = np.concatenate(
                    (self._by_child, np.arange(e, len(tables.edges), dtype=np.int32))
                )
            self._mutations(data, allele_mapper, positions)
        except Exception:
            tables.nodes.truncate(n)
            tables.edges.truncate(e)
            tables.mutations.truncate(m)
            self._end = self._end[:n]
            self._by_child = self._by_child[:e]
            raise
        self._merge_edges(e)
        if provenance_record is not None:
            tables.provenances.add_row(record=provenance_record)

    def compress_paths(self):
        """Replace identical copying paths with a shared ancestor in these tables."""
        tables = self.tables
        edges = tables.edges
        left, right, parent, child = edges.left, edges.right, edges.parent, edges.child
        times = tables.nodes.time
        # Keep only representative node IDs per hash. Compare column slices
        # before grouping, including in the event of a hash collision.
        candidates = collections.defaultdict(list)
        siblings = collections.defaultdict(list)
        for u in dict.fromkeys(child):
            path = self._path(u)
            key = hash(
                (left[path].tobytes(), right[path].tobytes(), parent[path].tobytes())
            )
            for rep in candidates[key]:
                ref = self._path(rep)
                if (
                    np.array_equal(left[path], left[ref])
                    and np.array_equal(right[path], right[ref])
                    and np.array_equal(parent[path], parent[ref])
                ):
                    siblings[rep].append(u)
                    break
            else:
                candidates[key].append(u)
                siblings[u] = [u]
        new_edges = []
        for rep, children in siblings.items():
            if len(children) < 2:
                continue
            path = self._path(rep)
            pc_time = np.min(times[parent[path]]) - PC_ANCESTOR_INCREMENT
            if pc_time <= max(times[children]):
                continue
            pc = tables.nodes.add_row(flags=NODE_IS_PC_ANCESTOR, time=pc_time)
            for row in path:
                new_edges.append((left[row], right[row], parent[row], pc))
            for u in children:
                parent[self._path(u)] = pc
        if new_edges:
            edges.set_columns(
                left=left,
                right=right,
                parent=parent,
                child=child,
                metadata=edges.metadata,
                metadata_offset=edge_bounds.offsets(len(edges)),
            )
            for start, end, donor, pc in new_edges:
                edges.add_row(
                    start,
                    end,
                    donor,
                    pc,
                    metadata=edge_bounds.metadata(start, start, end, end),
                )
            del left, right, parent, child
            tables.sort(
                site_start=len(tables.sites), mutation_start=len(tables.mutations)
            )
            self._index_paths()
