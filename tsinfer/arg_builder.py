"""Incremental copying paths and mutation ancestry for the matching panel."""

import bisect
import collections

import numpy as np
import tskit

PC_ANCESTOR_INCREMENT = 1.0 / (1 << 32)
NODE_IS_PC_ANCESTOR = 1 << 16

EDGE_BOUND_FIELDS = ("left_min", "left_max", "right_min", "right_max")
EDGE_METADATA_SCHEMA = tskit.MetadataSchema(
    {
        "codec": "struct",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            name: {"type": "integer", "binaryFormat": "i", "index": j}
            for j, name in enumerate(EDGE_BOUND_FIELDS)
        },
        "required": list(EDGE_BOUND_FIELDS),
    }
)


def _int32_coordinates(values):
    """Convert exact genomic coordinates to the schema's signed int32."""
    values = np.asarray(values)
    if not np.all(
        (values >= 0) & (values <= np.iinfo(np.int32).max) & (values == np.floor(values))
    ):
        raise ValueError(
            "Edge breakpoint coordinates must be nonnegative int32 integers"
        )
    return values.astype("<i4")


def edge_metadata(left_min, left_max, right_min, right_max):
    return dict(
        zip(
            EDGE_BOUND_FIELDS,
            map(int, _int32_coordinates([left_min, left_max, right_min, right_max])),
        )
    )


def _metadata_offsets(num_edges):
    return np.arange(num_edges + 1, dtype=np.uint64) * 16


def initialise_edge_metadata(edges):
    """Assign fixed endpoints to imported edges without breakpoint evidence."""
    if edges.metadata_schema == EDGE_METADATA_SCHEMA:
        return
    if len(edges.metadata):
        raise ValueError(
            "Reference edges contain metadata with an incompatible breakpoint schema"
        )
    left = edges.left
    right = edges.right
    left_bound = _int32_coordinates(left)
    right_bound = _int32_coordinates(right)
    bounds = np.column_stack((left_bound, left_bound, right_bound, right_bound))
    edges.set_columns(
        left=left,
        right=right,
        child=edges.child,
        parent=edges.parent,
        metadata=bounds.ravel().view(np.int8),
        metadata_offset=_metadata_offsets(len(edges)),
    )
    edges.metadata_schema = EDGE_METADATA_SCHEMA


def clipped_edge_metadata(edge, left, right):
    bounds = edge.metadata.copy()
    if left != edge.left:
        bounds["left_min"] = bounds["left_max"] = int(_int32_coordinates(left))
    if right != edge.right:
        bounds["right_min"] = bounds["right_max"] = int(_int32_coordinates(right))
    return bounds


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
        initialise_edge_metadata(tables.edges)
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
        bounds = _int32_coordinates(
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
            metadata_offset=_metadata_offsets(len(path)),
        )

    def _merge_edges(self, start):
        edges = self.tables.edges
        if start == len(edges):
            return
        parent = edges.parent
        times = self.tables.nodes.time

        def block_key(p):
            return times[p], p

        # Appended rows already have increasing (child, left) for each donor.
        delta = np.argsort(parent[start:], kind="stable") + start
        groups = np.split(delta, np.flatnonzero(np.diff(parent[delta])) + 1)
        groups.sort(key=lambda rows: block_key(parent[rows[0]]))
        # New rows for a donor go after its old rows. The first insertion
        # determines how much of the edge table can stay in place.
        ends = [
            bisect.bisect_right(
                parent, block_key(parent[rows[0]]), hi=start, key=block_key
            )
            for rows in groups
        ]
        prefix = ends[0]
        order = np.empty(len(edges) - prefix, dtype=np.int32)
        src = prefix
        dest = 0
        for end, rows in zip(ends, groups):
            count = end - src
            order[dest : dest + count] = np.arange(src, end, dtype=np.int32)
            dest += count
            order[dest : dest + len(rows)] = rows
            dest += len(rows)
            src = end
        order[dest:] = np.arange(src, start, dtype=np.int32)
        destinations = np.arange(prefix, len(edges), dtype=np.int32)
        if np.array_equal(order, destinations):
            return

        # Mutable tskit columns are copies. Gather each column separately so
        # the reordered suffix is the only set of edge columns we retain.
        columns = dict(
            left=edges.left[order],
            right=edges.right[order],
            parent=parent[order],
            child=edges.child[order],
            metadata=edges.metadata.reshape(-1, 16)[order].ravel(),
            metadata_offset=_metadata_offsets(len(order)),
        )
        edges.truncate(prefix)
        edges.append_columns(**columns)
        del columns
        inverse = np.arange(len(edges), dtype=np.int32)
        inverse[order] = destinations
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
        self,
        paired_results,
        allele_mapper,
        provenance_record=None,
        *,
        positions=None,
        path_compression=False,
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
        # Compression can change historical parents and restore edge order itself.
        # Otherwise merge only the newly appended rows into the existing order.
        compressed = path_compression and self.compress_paths()
        if not compressed:
            self._merge_edges(e)
        if provenance_record is not None:
            tables.provenances.add_row(record=provenance_record)

    def compress_paths(self):
        """Compress identical copying paths in place. Return whether edges changed."""
        tables = self.tables
        edges = tables.edges
        left, right, parent, child = edges.left, edges.right, edges.parent, edges.child
        times = tables.nodes.time
        # Keep only representative node IDs per hash. Compare column slices
        # before grouping, including in the event of a hash collision.
        candidates = collections.defaultdict(list)
        siblings = {}
        for u in range(len(self._end)):
            path = self._path(u)
            if len(path) == 0:
                continue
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
                    if rep not in siblings:
                        siblings[rep] = [rep]
                    siblings[rep].append(u)
                    break
            else:
                candidates[key].append(u)
        # Allocate node IDs in the same order as a traversal of sorted edges.
        # Only shared paths need an ordering key, even with unsorted new rows.
        shared_paths = []
        for rep, children in siblings.items():
            donors = parent[self._path(rep)]
            youngest = np.min(times[donors])
            if youngest - PC_ANCESTOR_INCREMENT > max(times[children]):
                first_donor = np.min(donors[times[donors] == youngest])
                shared_paths.append((youngest, first_donor, rep))
        if not shared_paths:
            return False

        new_edges = []
        for youngest, _, rep in sorted(shared_paths):
            path = self._path(rep)
            pc_time = youngest - PC_ANCESTOR_INCREMENT
            pc = tables.nodes.add_row(flags=NODE_IS_PC_ANCESTOR, time=pc_time)
            for row in path:
                new_edges.append((left[row], right[row], parent[row], pc))
            for u in siblings[rep]:
                parent[self._path(u)] = pc
        edges.set_columns(
            left=left,
            right=right,
            parent=parent,
            child=child,
            metadata=edges.metadata,
            metadata_offset=_metadata_offsets(len(edges)),
        )
        for start, end, donor, pc in new_edges:
            edges.add_row(
                start,
                end,
                donor,
                pc,
                metadata=edge_metadata(start, start, end, end),
            )
        del left, right, parent, child
        tables.sort(site_start=len(tables.sites), mutation_start=len(tables.mutations))
        self._index_paths()
        return True
