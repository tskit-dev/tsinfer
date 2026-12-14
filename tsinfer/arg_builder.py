"""Incremental copying paths and mutation ancestry for the matching panel."""

import bisect
import collections
import logging
import time

import numpy as np
import tskit

logger = logging.getLogger(__name__)

PC_ANCESTOR_INCREMENT = 1.0 / (1 << 32)
NODE_IS_PC_ANCESTOR = 1 << 16


def _breakpoint_schema(fields):
    return tskit.MetadataSchema(
        {
            "codec": "struct",
            "type": "object",
            "additionalProperties": False,
            "properties": {
                name: {"type": "integer", "binaryFormat": "i", "index": j}
                for j, name in enumerate(fields)
            },
            "required": list(fields),
        }
    )


EDGE_METADATA_SCHEMA = _breakpoint_schema(("left_min", "left_max"))
# Earlier matching checkpoints stored the shared breakpoint on both edges.
PREVIOUS_EDGE_METADATA_SCHEMA = _breakpoint_schema(
    ("left_min", "left_max", "right_min", "right_max")
)
EDGE_METADATA_BYTES = 2 * np.dtype("<i4").itemsize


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


def edge_metadata(left_min, left_max):
    bounds = _int32_coordinates([left_min, left_max])
    return {"left_min": int(bounds[0]), "left_max": int(bounds[1])}


def _metadata_offsets(num_edges):
    return np.arange(num_edges + 1, dtype=np.uint64) * EDGE_METADATA_BYTES


def initialise_edge_metadata(edges):
    """Preserve existing left bounds or fix imported edges at their called left."""
    if edges.metadata_schema == EDGE_METADATA_SCHEMA:
        return
    if edges.metadata_schema == PREVIOUS_EDGE_METADATA_SCHEMA:
        old_bounds = edges.metadata.view("<i4").reshape(-1, 4)
        bounds = old_bounds[:, :2]
    elif len(edges.metadata) == 0:
        left_bound = _int32_coordinates(edges.left)
        bounds = np.column_stack((left_bound, left_bound))
    else:
        raise ValueError(
            "Reference edges contain metadata with an incompatible breakpoint schema"
        )
    edges.set_columns(
        left=edges.left,
        right=edges.right,
        child=edges.child,
        parent=edges.parent,
        metadata=bounds.ravel().view(np.int8),
        metadata_offset=_metadata_offsets(len(edges)),
    )
    edges.metadata_schema = EDGE_METADATA_SCHEMA


def clipped_edge_metadata(edge, left):
    if left == edge.left:
        return edge.metadata
    return edge_metadata(left, left)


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
            self._compute_mutation_parents()
        self._index_paths()
        self._parents_changed = np.any(tables.mutations.parent != tskit.NULL)

    def _index_paths(self):
        edges = self.tables.edges
        child = edges.child
        order = np.lexsort((edges.left, child))
        self._by_child = order.astype(np.int32)
        counts = np.bincount(child, minlength=len(self.tables.nodes))
        self._end = np.cumsum(counts, dtype=np.int32)

    def _path(self, child):
        start = self._end[child - 1] if child > 0 else 0
        return self._by_child[start : self._end[child]]

    def _build_index(self):
        if not self.tables.has_index():
            start = time.monotonic()
            self.tables.build_index()
            logger.info(
                "Indexed matching panel edges in %.3fs", time.monotonic() - start
            )

    def _compute_mutation_parents(self):
        self._build_index()
        start = time.monotonic()
        self.tables.compute_mutation_parents()
        logger.info("Computed mutation parents in %.3fs", time.monotonic() - start)

    def tree_sequence(self):
        self._build_index()
        start = time.monotonic()
        ts = self.tables.tree_sequence()
        logger.info("Exported matching panel in %.3fs", time.monotonic() - start)
        return ts

    def dump(self, path):
        self._build_index()
        self.tables.dump(path)

    def _append_path(self, child, path, panel_nodes):
        if len(path) == 0:
            return
        path = sorted(path, key=lambda s: s.left)
        parents = [s.parent for s in path]
        if min(parents) < 0 or max(parents) >= panel_nodes:
            raise ValueError("Copying parent must belong to the previous panel")
        left = np.array([s.left for s in path])
        right = np.array([s.right for s in path])
        bounds = _int32_coordinates([(s.left_min, s.left_max) for s in path])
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
        parent_changes = np.diff(parent[delta])
        group_starts = np.flatnonzero(parent_changes) + 1
        groups = np.split(delta, group_starts)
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
            metadata=edges.metadata.reshape(-1, EDGE_METADATA_BYTES)[order].ravel(),
            metadata_offset=_metadata_offsets(len(order)),
        )
        edges.truncate(prefix)
        edges.append_columns(**columns)
        del columns
        inverse = np.arange(len(edges), dtype=np.int32)
        inverse[order] = destinations
        np.take(inverse, self._by_child, out=self._by_child, mode="clip")

    def _append_mutations(self, data, mapper):
        """Sort mutations and report whether a newly hit site has multiple mutations."""
        tables = self.tables
        if len(data) == 0:
            # Parent counts break ties in tskit's sort order. A parent computed
            # in the previous group can change the order even without new rows.
            if self._parents_changed:
                tables.sort(edge_start=len(tables.edges))
            return False
        sites, codes, nodes = np.asarray(data).T
        states = mapper.decode_mutations(sites, codes)
        for site, node, state in zip(sites, nodes, states):
            tables.mutations.add_row(site=site, node=node, derived_state=state)

        # tskit sorts mutations and remaps existing parent IDs. Edge ordering
        # is handled separately by the incremental merge or path compression.
        tables.sort(edge_start=len(tables.edges))
        # A new mutation at a previously unmutated site has no parent unless
        # another mutation in the same group also hits that site.
        sorted_sites = tables.mutations.site
        first = np.searchsorted(sorted_sites, sites, side="left")
        last = np.searchsorted(sorted_sites, sites, side="right")
        return np.any(last - first > 1)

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
        start = time.monotonic()
        node_start = len(tables.nodes)
        edge_start = len(tables.edges)
        mutation_start = len(tables.mutations)
        data = []
        ends = []
        try:
            jobs = sorted(paired_results, key=lambda pair: pair[0].haplotype_index)
            for job, result in jobs:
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
                self._append_path(child, result.path, node_start)
                ends.append(len(tables.edges))
                for mutation in result.mutations:
                    if positions is None:
                        positions = tables.sites.position
                    site = np.searchsorted(positions, mutation.position)
                    if site == len(positions) or positions[site] != mutation.position:
                        raise ValueError("Mutation position must be an inference site")
                    data.append((site, mutation.derived_state, child))
            self._end = np.append(self._end, np.asarray(ends, dtype=np.int32))
            if edge_start < len(tables.edges):
                new_edges = np.arange(edge_start, len(tables.edges), dtype=np.int32)
                self._by_child = np.concatenate((self._by_child, new_edges))
            paths_done = time.monotonic()
            check_parents = self._append_mutations(data, allele_mapper)
            mutations_done = time.monotonic()
        except Exception:
            tables.nodes.truncate(node_start)
            tables.edges.truncate(edge_start)
            tables.mutations.truncate(mutation_start)
            self._end = self._end[:node_start]
            self._by_child = self._by_child[:edge_start]
            raise
        # Compression can change historical parents and restore edge order itself.
        # Otherwise merge only the newly appended rows into the existing order.
        compressed = path_compression and self.compress_paths()
        compression_done = time.monotonic()
        if not compressed:
            self._merge_edges(edge_start)
        merge_done = time.monotonic()
        if check_parents:
            self._compute_mutation_parents()
        self._parents_changed = check_parents
        if provenance_record is not None:
            tables.provenances.add_row(record=provenance_record)
        logger.info(
            "Updated matching panel to %d nodes, %d edges, %d mutations: "
            "append_paths=%.3fs mutations=%.3fs compression=%.3fs "
            "edge_merge=%.3fs total=%.3fs",
            len(tables.nodes),
            len(tables.edges),
            len(tables.mutations),
            paths_done - start,
            mutations_done - paths_done,
            compression_done - mutations_done,
            merge_done - compression_done,
            time.monotonic() - start,
        )

    def compress_paths(self):
        """Compress identical copying paths in place. Return whether edges changed."""
        tables = self.tables
        edges = tables.edges
        left = edges.left
        right = edges.right
        parent = edges.parent
        child = edges.child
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
        if len(shared_paths) == 0:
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
                metadata=edge_metadata(start, start),
            )
        del left, right, parent, child
        tables.sort(site_start=len(tables.sites), mutation_start=len(tables.mutations))
        self._index_paths()
        return True
