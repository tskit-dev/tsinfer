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
#
"""
Test data helpers.

All helpers return in-memory zarr Groups (zarr v2 format) so tests require no
filesystem access. String arrays use zarr's VariableLengthUTF8 dtype to match
the convention used by bio2zarr.

Array dimension names (``_ARRAY_DIMENSIONS`` attrs) are set on every array so
that vcztools can interpret the stores as valid VCZ. ``vcz_to_vcf`` converts an
in-memory group to VCF text with vcztools.write_vcf.

Sample VCZ format
-----------------
Follows the bio2zarr VCF Zarr convention:

  call_genotype            (num_sites, num_samples, ploidy)  int8; -1 = missing
  variant_position         (num_sites,)                    int32
  variant_allele           (num_sites, n_alleles)           str
  variant_contig           (num_sites,)                    int8  -- index into contig_id
  variant_ancestral_allele (num_sites,)                    str
  contig_id                (n_contigs,)                  str
  contig_length            (n_contigs,)                  int64
  sample_id                (num_samples,)                  str

Any extra kwargs are stored as additional arrays under their keyword name.
Missing genotypes are encoded as -1 in call_genotype; call_genotype_mask is
not used.

Ancestor VCZ format
-------------------
Follows the format defined in design.md:

  call_genotype          (num_sites, num_ancestors, 1)            int8
  variant_position       (num_sites,)                           int32
  variant_allele         (num_sites, n_alleles)                 str
  sample_id              (num_ancestors,)                       str
  sample_time            (num_ancestors,)                       float64
  sample_start_position  (num_ancestors,)                       int32
  sample_end_position    (num_ancestors,)                       int32
  sample_focal_positions (num_ancestors, max_focal_positions)   int32
  sequence_intervals     (n_intervals, 2)                     int32
"""

from __future__ import annotations

import io
import pathlib

import numpy as np
import vcztools
import zarr
from zarr.core.dtype.npy.string import VariableLengthUTF8

from tsinfer import config

_VLEN_STR = VariableLengthUTF8()
_ZARR_FORMAT = 2


def _open_memory_group() -> zarr.Group:
    store = zarr.storage.MemoryStore()
    return zarr.open_group(store, mode="w", zarr_format=_ZARR_FORMAT)


def _arr(group: zarr.Group, name: str, data: np.ndarray, dims: list[str]) -> zarr.Array:
    """Create a numeric array and set its _ARRAY_DIMENSIONS attribute."""
    a = group.create_array(name, data=data)
    a.attrs["_ARRAY_DIMENSIONS"] = dims
    return a


def _str_array(
    group: zarr.Group, name: str, data: np.ndarray, dims: list[str]
) -> zarr.Array:
    """Create a variable-length string array and set its _ARRAY_DIMENSIONS attribute."""
    data = np.asarray(data)
    a = group.create_array(name, shape=data.shape, dtype=_VLEN_STR)
    a[:] = data
    a.attrs["_ARRAY_DIMENSIONS"] = dims
    return a


def make_sample_vcz(
    genotypes: np.ndarray,
    positions: np.ndarray,
    alleles: np.ndarray,
    ancestral_state: np.ndarray,
    sequence_length: int,
    contig_id: str = "1",
    sample_ids: np.ndarray | None = None,
    **kwargs,
) -> zarr.Group:
    """
    Build an in-memory sample VCZ store.

    Parameters
    ----------
    genotypes:
        Integer array of shape (num_sites, num_samples, ploidy). Use -1 for missing.
    positions:
        Integer array of shape (num_sites,) giving genomic positions.
    alleles:
        String array of shape (num_sites, n_alleles). Allele 0 should be the
        reference allele; ancestral allele is specified separately.
    ancestral_state:
        String array of shape (num_sites,). The ancestral allele at each site.
        Stored as ``variant_ancestral_allele``.
    sequence_length:
        Length of the contig in base pairs.
    contig_id:
        Name of the single contig (default ``"1"``).
    sample_ids:
        String array of shape (num_samples,). Defaults to ``sample_0``, ``sample_1``, …
    **kwargs:
        Additional arrays to store verbatim (e.g. ``sample_time=…``).
        Each is written as a zarr array under its keyword name.
        Dimension names are inferred from shape: first axis matching num_sites gets
        ``"variants"``; first axis matching num_samples gets ``"samples"``.
    """
    genotypes = np.asarray(genotypes, dtype=np.int8)
    positions = np.asarray(positions, dtype=np.int32)
    alleles = np.asarray(alleles)
    ancestral_state = np.asarray(ancestral_state)

    num_sites, num_samples, ploidy = genotypes.shape

    if sample_ids is None:
        sample_ids = np.array([f"sample_{i}" for i in range(num_samples)])

    root = _open_memory_group()

    _arr(root, "call_genotype", genotypes, ["variants", "samples", "ploidy"])
    _arr(root, "variant_position", positions, ["variants"])
    _arr(root, "variant_contig", np.zeros(num_sites, dtype=np.int8), ["variants"])
    _str_array(root, "variant_allele", alleles, ["variants", "alleles"])
    _str_array(root, "variant_ancestral_allele", ancestral_state, ["variants"])
    _str_array(root, "contig_id", np.array([contig_id]), ["contigs"])
    _arr(
        root,
        "contig_length",
        np.array([sequence_length], dtype=np.int64),
        ["contigs"],
    )
    _str_array(root, "sample_id", sample_ids, ["samples"])

    for name, value in kwargs.items():
        arr = np.asarray(value)
        # Infer leading dimension name from shape
        if arr.shape and arr.shape[0] == num_sites:
            leading = ["variants"]
        elif arr.shape and arr.shape[0] == num_samples:
            leading = ["samples"]
        else:
            leading = ["unknown"]
        dims = leading + [f"dim_{i}" for i in range(1, arr.ndim)]
        if arr.dtype.kind in ("U", "S", "O"):
            _str_array(root, name, arr, dims)
        else:
            _arr(root, name, arr, dims)

    return root


def make_ancestor_vcz(
    genotypes: np.ndarray,
    positions: np.ndarray,
    alleles: np.ndarray,
    times: np.ndarray,
    focal_positions: np.ndarray,
    sequence_intervals: np.ndarray,
    sample_ids: np.ndarray | None = None,
    contig_id: str = "1",
    contig_length: int = 1000,
) -> zarr.Group:
    """
    Build an in-memory ancestor VCZ store.

    Parameters
    ----------
    genotypes:
        Integer array of shape (num_sites, num_ancestors, 1). Use -1 for missing
        flanks; 0 for ancestral, 1 for derived within the ancestor's span.
    positions:
        Integer array of shape (num_sites,) — inference site positions.
    alleles:
        String array of shape (num_sites, n_alleles). Allele 0 is ancestral,
        allele 1 is derived.
    times:
        Float array of shape (num_ancestors,). Drives epoch ordering (older = larger).
    focal_positions:
        Integer array of shape (num_ancestors, max_focal_positions). Genomic
        positions of focal sites. Unused slots padded with -2.
    sequence_intervals:
        Integer array of shape (n_intervals, 2) giving [start, end) coordinate
        pairs for regions containing inference sites.
    sample_ids:
        String array of shape (num_ancestors,). Defaults to
        ``a0``, ``a1``, …
    """
    genotypes = np.asarray(genotypes, dtype=np.int8)
    positions = np.asarray(positions, dtype=np.int32)
    alleles = np.asarray(alleles)
    times = np.asarray(times, dtype=np.float64)
    focal_positions = np.asarray(focal_positions, dtype=np.int32)
    sequence_intervals = np.asarray(sequence_intervals, dtype=np.int32)

    num_sites, num_ancestors, _ = genotypes.shape

    if sample_ids is None:
        sample_ids = np.array([f"a{i}" for i in range(num_ancestors)])

    # Derive start/end positions from missing data pattern in genotypes.
    # Within an ancestor's span, values are 0 or 1; flanks are -1.
    start_positions = np.empty(num_ancestors, dtype=np.int32)
    end_positions = np.empty(num_ancestors, dtype=np.int32)
    for i in range(num_ancestors):
        hap = genotypes[:, i, 0]
        non_missing = np.where(hap != -1)[0]
        if len(non_missing) == 0:
            # All-missing ancestor: use first position and last + 1
            start_positions[i] = positions[0]
            end_positions[i] = positions[-1] + 1
        else:
            start_positions[i] = positions[non_missing[0]]
            # Exclusive end: last site position + 1
            end_positions[i] = positions[non_missing[-1]] + 1

    root = _open_memory_group()

    _arr(root, "call_genotype", genotypes, ["variants", "samples", "ploidy"])
    _arr(root, "variant_position", positions, ["variants"])
    _str_array(root, "variant_allele", alleles, ["variants", "alleles"])
    _str_array(root, "sample_id", sample_ids, ["samples"])
    _arr(root, "sample_time", times, ["samples"])
    _arr(root, "sample_start_position", start_positions, ["samples"])
    _arr(root, "sample_end_position", end_positions, ["samples"])
    _arr(root, "sample_focal_positions", focal_positions, ["samples", "focal_alleles"])
    _arr(root, "sequence_intervals", sequence_intervals, ["intervals", "coords"])

    # Contig metadata — required for vcztools compatibility
    _str_array(root, "contig_id", np.array([contig_id]), ["contigs"])
    _arr(root, "contig_length", np.array([contig_length], dtype=np.int64), ["contigs"])
    _arr(root, "variant_contig", np.zeros(num_sites, dtype=np.int8), ["variants"])

    return root


def set_contigs(
    root: zarr.Group,
    contig_ids: list[str],
    contig_lengths: list[int] | None,
    contig_index: int,
) -> zarr.Group:
    """
    Replace the contig header of a VCZ store and place all its variants on
    ``contig_ids[contig_index]``. If ``contig_lengths`` is None the
    ``contig_length`` array is removed. Returns the modified store.
    """
    num_sites = root["variant_position"].shape[0]
    for name in ["contig_id", "contig_length", "variant_contig"]:
        if name in root:
            del root[name]
    _str_array(root, "contig_id", np.array(contig_ids), ["contigs"])
    if contig_lengths is not None:
        lengths = np.array(contig_lengths, dtype=np.int64)
        _arr(root, "contig_length", lengths, ["contigs"])
    variant_contig = np.full(num_sites, contig_index, dtype=np.int8)
    _arr(root, "variant_contig", variant_contig, ["variants"])
    return root


def combine_contigs(
    stores: list[zarr.Group],
    contig_ids: list[str],
    variants_chunk_size: int,
) -> zarr.Group:
    """
    Concatenate single-contig sample stores (with identical samples) into one
    multi-contig store, with variants from ``stores[j]`` on ``contig_ids[j]``.
    Variants-dimensioned arrays are chunked by ``variants_chunk_size``, so
    that contig boundaries can fall within chunks.
    """
    max_alleles = max(store["variant_allele"].shape[1] for store in stores)
    genotypes = []
    positions = []
    alleles = []
    ancestral_state = []
    variant_contig = []
    for j, store in enumerate(stores):
        num_sites = store["variant_position"].shape[0]
        genotypes.append(store["call_genotype"][:])
        positions.append(store["variant_position"][:])
        store_alleles = np.full((num_sites, max_alleles), "", dtype=object)
        store_alleles[:, : store["variant_allele"].shape[1]] = store["variant_allele"][:]
        alleles.append(store_alleles)
        ancestral_state.append(store["variant_ancestral_allele"][:])
        variant_contig.append(np.full(num_sites, j, dtype=np.int8))
    genotypes = np.concatenate(genotypes)
    contig_lengths = [int(store["contig_length"][0]) for store in stores]

    root = _open_memory_group()
    _arr(root, "call_genotype", genotypes, ["variants", "samples", "ploidy"])
    _arr(root, "variant_position", np.concatenate(positions), ["variants"])
    _arr(root, "variant_contig", np.concatenate(variant_contig), ["variants"])
    _str_array(root, "variant_allele", np.concatenate(alleles), ["variants", "alleles"])
    _str_array(
        root,
        "variant_ancestral_allele",
        np.concatenate(ancestral_state),
        ["variants"],
    )
    _str_array(root, "contig_id", np.array(contig_ids), ["contigs"])
    _arr(root, "contig_length", np.array(contig_lengths, dtype=np.int64), ["contigs"])
    _str_array(root, "sample_id", stores[0]["sample_id"][:], ["samples"])
    return rechunk_variants(root, variants_chunk_size)


def save_vcz(root: zarr.Group, path) -> pathlib.Path:
    """
    Write an in-memory VCZ group to a directory store at *path*, keeping
    each array's chunks and attributes (e.g. ``_ARRAY_DIMENSIONS``, which
    vcztools needs). Returns the path.
    """
    path = pathlib.Path(path)
    out = zarr.open_group(path, mode="w", zarr_format=_ZARR_FORMAT)
    out.attrs.update(root.attrs.asdict())
    for name in root.array_keys():
        array = root[name]
        data = array[:]
        if data.dtype.kind in ("U", "S", "O", "T"):
            a = out.create_array(
                name, shape=data.shape, dtype=_VLEN_STR, chunks=array.chunks
            )
            a[:] = data
        else:
            a = out.create_array(name, data=data, chunks=array.chunks)
        a.attrs.update(array.attrs.asdict())
    return path


def rechunk_variants(root: zarr.Group, variants_chunk_size: int) -> zarr.Group:
    """
    Rewrite every variants-dimensioned array of a store so that it is chunked
    by ``variants_chunk_size`` along the variants dimension. Returns the store.
    """
    for name in list(root.array_keys()):
        array = root[name]
        dims = array.attrs["_ARRAY_DIMENSIONS"]
        if dims[0] != "variants":
            continue
        data = array[:]
        is_str = data.dtype.kind in ("U", "S", "O", "T")
        chunks = (variants_chunk_size,) + data.shape[1:]
        del root[name]
        if is_str:
            a = root.create_array(name, shape=data.shape, dtype=_VLEN_STR, chunks=chunks)
            a[:] = data
        else:
            a = root.create_array(name, data=data, chunks=chunks)
        a.attrs["_ARRAY_DIMENSIONS"] = dims
    return root


def add_region_index(root: zarr.Group) -> zarr.Group:
    """
    Add the ``variant_length`` and ``region_index`` arrays that vcztools needs
    for ``regions`` and ``targets`` filtering (as written by bio2zarr), with
    one region index row per contig within each variant chunk. Returns the
    store.
    """
    positions = root["variant_position"][:]
    contigs = root["variant_contig"][:]
    ref_lengths = np.array([len(a) for a in root["variant_allele"][:, 0].tolist()])
    chunk_size = root["variant_position"].chunks[0]
    variant_length = root.create_array(
        "variant_length", data=ref_lengths.astype(np.int32), chunks=(chunk_size,)
    )
    variant_length.attrs["_ARRAY_DIMENSIONS"] = ["variants"]
    ends = positions + ref_lengths - 1
    rows = []
    for start in range(0, len(positions), chunk_size):
        chunk = slice(start, start + chunk_size)
        for contig in np.unique(contigs[chunk]).tolist():
            in_contig = contigs[chunk] == contig
            chunk_positions = positions[chunk][in_contig]
            chunk_ends = ends[chunk][in_contig]
            rows.append(
                [
                    start // chunk_size,
                    contig,
                    chunk_positions[0],
                    chunk_ends[-1],
                    np.max(chunk_ends),
                    len(chunk_positions),
                ]
            )
    region_index = np.array(rows, dtype=np.int32).reshape(-1, 6)
    _arr(
        root,
        "region_index",
        region_index,
        ["region_index_values", "region_index_fields"],
    )
    return root


def vcz_to_vcf(root: zarr.Group, *, no_version: bool = True) -> str:
    """
    Convert an in-memory VCZ group to VCF text using ``vcztools.write_vcf``.

    Returns the full VCF as a string. ``no_version`` suppresses the vcztools
    version and command line in the header for deterministic output in tests.
    """
    output = io.StringIO()
    with vcztools.VczReader(root) as reader:
        vcztools.write_vcf(reader, output, no_version=no_version)
    return output.getvalue()


def ts_to_sample_vcz(
    ts,
    ancestral_allele: str = "REF",
    contig_id: str | None = None,
) -> zarr.Group:
    """
    Convert a tskit TreeSequence to an in-memory sample VCZ store.

    Each tskit individual becomes one sample; ploidy is inferred from the
    number of nodes per individual (falls back to 1 if no individuals).

    Parameters
    ----------
    ts:
        A ``tskit.TreeSequence``.
    ancestral_allele:
        Controls which allele is used as the ancestral state.
        ``"REF"`` (default) uses allele 0 at each site; ``"ANCESTRAL"`` uses
        ``site.ancestral_state`` where available, falling back to allele 0.
    contig_id:
        Name to use for the single contig. Defaults to ``"1"``.
    """
    if ts.num_sites == 0:
        raise ValueError("Tree sequence has no sites")

    # Determine ploidy and sample layout
    if ts.num_individuals > 0:
        ploidy = len(list(ts.individuals())[0].nodes)
        num_samples = ts.num_individuals
        sample_nodes = np.array(
            [node for ind in ts.individuals() for node in ind.nodes], dtype=np.int32
        )
        sample_ids = np.array(
            [f"tsk_{i}" for i in range(num_samples)],
        )
    else:
        ploidy = 1
        num_samples = ts.num_samples
        sample_nodes = np.array(ts.samples(), dtype=np.int32)
        sample_ids = np.array([f"tsk_{i}" for i in range(num_samples)])

    num_sites = ts.num_sites

    # Collect variants
    positions = np.empty(num_sites, dtype=np.int32)
    # Determine max alleles across all sites
    max_alleles = max(len(v.alleles) for v in ts.variants())
    all_alleles = np.empty((num_sites, max_alleles), dtype=object)
    all_alleles[:] = ""
    anc_state = np.empty(num_sites, dtype=object)
    genotypes = np.empty((num_sites, num_samples, ploidy), dtype=np.int8)

    for s_idx, variant in enumerate(ts.variants(samples=sample_nodes)):
        positions[s_idx] = int(variant.site.position)
        site_alleles = variant.alleles  # tuple of str, None for missing
        for a_idx, allele in enumerate(site_alleles):
            all_alleles[s_idx, a_idx] = allele if allele is not None else ""

        if ancestral_allele == "ANCESTRAL":
            anc = variant.site.ancestral_state
            anc_state[s_idx] = anc if anc else site_alleles[0]
        else:
            anc_state[s_idx] = site_alleles[0]

        # Reshape flat haplotype genotypes to (num_samples, ploidy)
        gt_flat = variant.genotypes  # (num_samples * ploidy,)
        genotypes[s_idx] = gt_flat.reshape(num_samples, ploidy)

    sequence_length = int(ts.sequence_length)
    if contig_id is None:
        contig_id = "1"

    return make_sample_vcz(
        genotypes=genotypes,
        positions=positions,
        alleles=all_alleles,
        ancestral_state=anc_state,
        sequence_length=sequence_length,
        contig_id=contig_id,
        sample_ids=sample_ids,
    )


def biallelic_sites_vcz(
    store: zarr.Group, samples: np.ndarray | None = None
) -> zarr.Group:
    """
    Return a copy of a sample VCZ store, restricted to the specified sample
    indexes (default: all), keeping only the sites where every genotype is 0,
    1 or missing. With allele 0 as the ancestral allele (as produced by
    ``ts_to_sample_vcz``), the result is valid input for ancestor generation.
    """
    genotypes = store["call_genotype"][:]
    sample_ids = store["sample_id"][:]
    if samples is not None:
        genotypes = genotypes[:, samples]
        sample_ids = sample_ids[samples]
    num_sites = genotypes.shape[0]
    keep = np.all(genotypes.reshape(num_sites, -1) <= 1, axis=1)
    return make_sample_vcz(
        genotypes=genotypes[keep],
        positions=store["variant_position"][:][keep],
        alleles=store["variant_allele"][:][keep],
        ancestral_state=store["variant_ancestral_allele"][:][keep],
        sequence_length=int(store["contig_length"][0]),
        contig_id=str(store["contig_id"][0]),
        sample_ids=sample_ids,
    )


def make_match_job(
    haplotype_index=0,
    source="test",
    sample_id="s0",
    ploidy_index=0,
    time=0.5,
    start_position=0,
    end_position=100,
    group=0,
    node_flags=1,
    individual_id=None,
    population_id=None,
):
    """Create a MatchJob with sensible defaults for testing."""
    return config.MatchJob(
        haplotype_index=haplotype_index,
        source=source,
        sample_id=sample_id,
        ploidy_index=ploidy_index,
        time=time,
        start_position=start_position,
        end_position=end_position,
        group=group,
        node_flags=node_flags,
        individual_id=individual_id,
        population_id=population_id,
    )
