"""Breakpoint intervals carried by the edges of a matching panel."""

import numpy as np
import tskit

FIELDS = ("left_min", "left_max", "right_min", "right_max")
SCHEMA = tskit.MetadataSchema(
    {
        "codec": "struct",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            name: {"type": "integer", "binaryFormat": "i", "index": j}
            for j, name in enumerate(FIELDS)
        },
        "required": list(FIELDS),
    }
)


def coordinates(values):
    """Convert exact genomic coordinates to the schema's signed int32."""
    values = np.asarray(values)
    if not np.all(
        (values >= 0) & (values <= np.iinfo(np.int32).max) & (values == np.floor(values))
    ):
        raise ValueError(
            "Edge breakpoint coordinates must be nonnegative int32 integers"
        )
    return values.astype("<i4")


def metadata(left_min, left_max, right_min, right_max):
    return dict(
        zip(FIELDS, map(int, coordinates([left_min, left_max, right_min, right_max])))
    )


def offsets(num_edges):
    return np.arange(num_edges + 1, dtype=np.uint64) * 16


def set_bounds(edges, bounds):
    edges.set_columns(
        left=edges.left,
        right=edges.right,
        child=edges.child,
        parent=edges.parent,
        metadata=bounds.ravel().view(np.int8),
        metadata_offset=offsets(len(edges)),
    )
    edges.metadata_schema = SCHEMA


def fixed_bounds(edges):
    left = coordinates(edges.left)
    right = coordinates(edges.right)
    return np.column_stack((left, left, right, right))


def initialise(edges):
    """Edges imported without breakpoint evidence have fixed endpoints."""
    if edges.metadata_schema != SCHEMA:
        if len(edges.metadata):
            raise ValueError(
                "Reference edges contain metadata with an incompatible breakpoint schema"
            )
        set_bounds(edges, fixed_bounds(edges))


def clipped(edge, left, right):
    bounds = edge.metadata.copy()
    if left != edge.left:
        bounds["left_min"] = bounds["left_max"] = int(coordinates(left))
    if right != edge.right:
        bounds["right_min"] = bounds["right_max"] = int(coordinates(right))
    return bounds
