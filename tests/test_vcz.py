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
Tests for tsinfer.vcz: open_store, resolve_field, and convenience accessors.
"""

from __future__ import annotations

import logging
import threading
import time

import helpers
import numpy as np
import pytest
import zarr

from tsinfer import config, vcz

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_store():
    """A small in-memory sample VCZ with 3 sites and 2 diploid samples."""
    gt = np.array([[[0, 1], [1, 0]], [[1, 1], [0, 0]], [[0, 0], [1, 1]]], dtype=np.int8)
    return helpers.make_sample_vcz(
        gt,
        positions=[100, 300, 500],
        alleles=[["A", "T"], ["C", "G"], ["A", "C"]],
        ancestral_state=["A", "C", "A"],
        sequence_length=1000,
        sample_ids=np.array(["s0", "s1"]),
        site_mask=np.array([False, True, False]),
        sample_time=np.array([0.0, 1.5]),
    )


def _make_annotation_vcz(positions, field_name, values):
    """
    Build a minimal annotation VCZ containing variant_position and one field.
    Uses helpers.make_sample_vcz with dummy genotypes so the _ARRAY_DIMENSIONS attrs
    are set correctly, then adds the extra field manually.
    """
    n = len(positions)
    gt = np.zeros((n, 1, 1), dtype=np.int8)
    store = helpers.make_sample_vcz(
        gt,
        positions=positions,
        alleles=[["A", "T"]] * n,
        ancestral_state=["A"] * n,
        sequence_length=max(positions) + 100,
        **{field_name: np.asarray(values)},
    )
    return store


# ---------------------------------------------------------------------------
# open_store
# ---------------------------------------------------------------------------


def _all_variants(store):
    """All variants of a single-contig store, for VCZHaplotypeReader."""
    source = config.Source(path=store, name="all", contig=str(store["contig_id"][0]))
    return vcz.select_source_variants(store, source)


def _view(sources, ancestral_state, contig_id=None):
    """A MultiSourceView, with the contig resolved as the pipeline does."""
    if isinstance(sources, config.Source):
        sources = [sources]
    resolved = vcz.resolve_sources(sources, ancestral_state, contig_id)
    return vcz.MultiSourceView(resolved.sources, resolved.ancestral_state)


def _haplotype_reader(sources, positions, ancestral_alleles, contig_id=None, **kwargs):
    """A HaplotypeReader, with the contig resolved as the pipeline does."""
    resolved = vcz.resolve_sources(list(sources.values()), None, contig_id)
    resolved_sources = dict(zip(sources.keys(), resolved.sources))
    return vcz.HaplotypeReader(resolved_sources, positions, ancestral_alleles, **kwargs)


class TestOpenStore:
    def test_passthrough_zarr_group(self, sample_store):
        result = vcz.open_store(sample_store)
        assert result is sample_store

    def test_opens_path_on_disk(self, tmp_path):
        # Write and re-open a zarr v2 store from disk
        store_path = tmp_path / "test.vcz"
        root = zarr.open_group(str(store_path), mode="w", zarr_format=2)
        root.create_array("x", data=np.array([1, 2, 3]))
        opened = vcz.open_store(store_path)
        assert isinstance(opened, zarr.Group)
        np.testing.assert_array_equal(opened["x"][:], [1, 2, 3])

    def test_opens_string_path(self, tmp_path):
        store_path = tmp_path / "test.vcz"
        root = zarr.open_group(str(store_path), mode="w", zarr_format=2)
        root.create_array("y", data=np.array([7]))
        opened = vcz.open_store(str(store_path))
        assert isinstance(opened, zarr.Group)


# ---------------------------------------------------------------------------
# resolve_field — None
# ---------------------------------------------------------------------------


class TestResolveFieldNone:
    def test_none_returns_none(self, sample_store):
        assert vcz.resolve_field(sample_store, None, "variant_position", 3) is None


# ---------------------------------------------------------------------------
# resolve_field — string (field in store)
# ---------------------------------------------------------------------------


class TestResolveFieldString:
    def test_site_mask_from_store(self, sample_store):
        result = vcz.resolve_field(sample_store, "site_mask", "variant_position", 3)
        np.testing.assert_array_equal(result, [False, True, False])

    def test_sample_time_from_store(self, sample_store):
        result = vcz.resolve_field(sample_store, "sample_time", "sample_id", 2)
        np.testing.assert_array_almost_equal(result, [0.0, 1.5])

    def test_missing_field_raises(self, sample_store):
        with pytest.raises((KeyError, Exception)):
            vcz.resolve_field(sample_store, "no_such_field", "variant_position", 3)


# ---------------------------------------------------------------------------
# resolve_field — scalar
# ---------------------------------------------------------------------------


class TestResolveFieldScalar:
    def test_integer_scalar(self, sample_store):
        result = vcz.resolve_field(sample_store, 1, "variant_position", 3)
        np.testing.assert_array_equal(result, [1, 1, 1])
        assert len(result) == 3

    def test_float_scalar(self, sample_store):
        result = vcz.resolve_field(sample_store, 2.5, "sample_id", 2)
        np.testing.assert_array_almost_equal(result, [2.5, 2.5])
        assert len(result) == 2

    def test_zero_scalar(self, sample_store):
        result = vcz.resolve_field(sample_store, 0, "variant_position", 3)
        np.testing.assert_array_equal(result, [0, 0, 0])


# ---------------------------------------------------------------------------
# resolve_field — dict join on variant_position
# ---------------------------------------------------------------------------


class TestResolveFieldDictPosition:
    def test_all_positions_match(self, sample_store):
        # Annotation covers all 3 positions in sample_store
        ann = _make_annotation_vcz(
            positions=[100, 300, 500],
            field_name="filter_flag",
            values=[False, True, False],
        )
        spec = {"path": ann, "field": "filter_flag"}
        result = vcz.resolve_field(sample_store, spec, "variant_position", 3)
        np.testing.assert_array_equal(result, [False, True, False])

    def test_partial_match_fills_missing(self, sample_store):
        # Annotation only covers positions 100 and 500; 300 is missing
        ann = _make_annotation_vcz(
            positions=[100, 500],
            field_name="filter_flag",
            values=[True, True],
        )
        spec = {"path": ann, "field": "filter_flag"}
        result = vcz.resolve_field(
            sample_store, spec, "variant_position", 3, fill_value=False
        )
        np.testing.assert_array_equal(result, [True, False, True])

    def test_no_matches_all_fill(self, sample_store):
        # Annotation has completely different positions
        ann = _make_annotation_vcz(
            positions=[999],
            field_name="flag",
            values=[True],
        )
        spec = {"path": ann, "field": "flag"}
        result = vcz.resolve_field(
            sample_store, spec, "variant_position", 3, fill_value=False
        )
        np.testing.assert_array_equal(result, [False, False, False])

    def test_float_values(self, sample_store):
        ann = _make_annotation_vcz(
            positions=[100, 300, 500],
            field_name="score",
            values=[1.0, 2.0, 3.0],
        )
        spec = {"path": ann, "field": "score"}
        result = vcz.resolve_field(
            sample_store, spec, "variant_position", 3, fill_value=0.0
        )
        np.testing.assert_array_almost_equal(result, [1.0, 2.0, 3.0])

    def test_fill_value_default_is_none(self, sample_store):
        ann = _make_annotation_vcz(
            positions=[100],
            field_name="flag",
            values=[True],
        )
        spec = {"path": ann, "field": "flag"}
        result = vcz.resolve_field(sample_store, spec, "variant_position", 3)
        # positions 300 and 500 have no match → fill with None
        assert result[1] is None
        assert result[2] is None


# ---------------------------------------------------------------------------
# resolve_field — dict join on sample_id
# ---------------------------------------------------------------------------


class TestResolveFieldDictSampleId:
    def test_all_samples_match(self, sample_store):
        gt = np.zeros((1, 2, 1), dtype=np.int8)
        ann = helpers.make_sample_vcz(
            gt,
            positions=[1],
            alleles=[["A", "T"]],
            ancestral_state=["A"],
            sequence_length=100,
            sample_ids=np.array(["s0", "s1"]),
            age=np.array([10.0, 20.0]),
        )
        spec = {"path": ann, "field": "age"}
        result = vcz.resolve_field(sample_store, spec, "sample_id", 2, fill_value=0.0)
        np.testing.assert_array_almost_equal(result, [10.0, 20.0])

    def test_partial_match_fills_missing(self, sample_store):
        # Annotation only has s0
        gt = np.zeros((1, 1, 1), dtype=np.int8)
        ann = helpers.make_sample_vcz(
            gt,
            positions=[1],
            alleles=[["A", "T"]],
            ancestral_state=["A"],
            sequence_length=100,
            sample_ids=np.array(["s0"]),
            age=np.array([5.0]),
        )
        spec = {"path": ann, "field": "age"}
        result = vcz.resolve_field(sample_store, spec, "sample_id", 2, fill_value=0.0)
        np.testing.assert_array_almost_equal(result, [5.0, 0.0])


# ---------------------------------------------------------------------------
# resolve_field — bad input
# ---------------------------------------------------------------------------


class TestResolveFieldErrors:
    def test_invalid_type_raises(self, sample_store):
        with pytest.raises(TypeError):
            vcz.resolve_field(sample_store, [1, 2, 3], "variant_position", 3)

    def test_dict_missing_path_raises(self, sample_store):
        with pytest.raises(ValueError, match="path"):
            vcz.resolve_field(sample_store, {"field": "x"}, "variant_position", 3)

    def test_dict_missing_field_raises(self, sample_store):
        with pytest.raises(ValueError, match="field"):
            vcz.resolve_field(sample_store, {"path": "ann.vcz"}, "variant_position", 3)


# ---------------------------------------------------------------------------
# Convenience accessors
# ---------------------------------------------------------------------------


class TestConvenienceAccessors:
    def test_num_contigs(self, sample_store):
        assert vcz.num_contigs(sample_store) == 1


def _contig_store(contig_ids, contig_lengths, contig_index, num_sites=2):
    gt = np.zeros((num_sites, 1, 1), dtype=np.int8)
    positions = np.arange(num_sites, dtype=np.int32) * 10 + 10
    store = helpers.make_sample_vcz(
        gt,
        positions,
        [["A", "T"]] * num_sites,
        ["A"] * num_sites,
        sequence_length=1000,
    )
    return helpers.set_contigs(store, contig_ids, contig_lengths, contig_index)


def _resolve(stores, contig_id=None, store_contig_ids=None):
    """resolve_contig over stores labelled s0, s1, ..."""
    if store_contig_ids is None:
        store_contig_ids = [None] * len(stores)
    labelled = {
        f"s{j}": (store, store_contig_id)
        for j, (store, store_contig_id) in enumerate(zip(stores, store_contig_ids))
    }
    return vcz.resolve_contig(labelled, contig_id)


class TestResolveContig:
    def test_single_contig(self, sample_store):
        contig = _resolve([sample_store])
        assert contig == vcz.Contig(id="1", length=1000, store_ids={"s0": "1"})

    def test_custom_length(self):
        gt = np.zeros((1, 1, 1), dtype=np.int8)
        store = helpers.make_sample_vcz(
            gt, [10], [["A", "T"]], ["A"], sequence_length=999_999
        )
        assert _resolve([store]).length == 999_999

    @pytest.mark.parametrize("contig_index", [0, 1, 2])
    def test_multi_contig_header(self, contig_index):
        store = _contig_store(["chr1", "chr2", "chr3"], [3000, 2000, 1000], contig_index)
        contig = _resolve([store])
        assert contig.id == ["chr1", "chr2", "chr3"][contig_index]
        assert contig.length == [3000, 2000, 1000][contig_index]

    def test_variants_on_multiple_contigs(self):
        store = _contig_store(["chr1", "chr2"], [3000, 2000], 0)
        store["variant_contig"][1] = 1
        with pytest.raises(ValueError, match=r"multiple contigs \['chr1', 'chr2'\]"):
            _resolve([store])

    def test_agreeing_stores(self):
        store1 = _contig_store(["chr1", "chr2"], [3000, 2000], 1)
        store2 = _contig_store(["chr2"], [2000], 0)
        contig = _resolve([store1, store2])
        assert contig == vcz.Contig(
            id="chr2", length=2000, store_ids={"s0": "chr2", "s1": "chr2"}
        )

    @pytest.mark.parametrize("order", [1, -1])
    def test_length_from_one_store(self, order):
        store1 = _contig_store(["chr1", "chr2"], None, 1)
        store2 = _contig_store(["chr1", "chr2"], [3000, 2000], 1)
        stores = [store1, store2][::order]
        assert _resolve(stores).length == 2000

    def test_conflicting_lengths(self):
        store1 = _contig_store(["chr2"], [2000], 0)
        store2 = _contig_store(["chr2"], [2001], 0)
        with pytest.warns(UserWarning, match="conflicting lengths"):
            contig = _resolve([store1, store2])
        assert contig.length == 2001

    def test_no_lengths(self):
        store1 = _contig_store(["chr2"], None, 0)
        store2 = _contig_store(["chr2"], None, 0)
        with pytest.raises(ValueError, match="must provide contig_length"):
            _resolve([store1, store2])

    def test_no_variants_single_declared_contig(self):
        store = _contig_store(["chr1"], [3000], 0, num_sites=0)
        assert _resolve([store]).id == "chr1"

    def test_no_variants_several_declared_contigs(self):
        store1 = _contig_store(["chr1", "chr2"], [3000, 2000], 0, num_sites=0)
        store2 = _contig_store(["chr1", "chr2"], [3000, 2000], 1)
        with pytest.raises(ValueError, match="s0: the store has no variants"):
            _resolve([store1, store2])

    def test_no_variants_with_top_level_contig(self):
        store1 = _contig_store(["chr1", "chr2"], [3000, 2000], 0, num_sites=0)
        store2 = _contig_store(["chr1", "chr2"], [3000, 2000], 1)
        assert _resolve([store1, store2], "chr2").store_ids == {
            "s0": "chr2",
            "s1": "chr2",
        }

    def test_top_level_contig(self):
        store = _contig_store(["chr1", "chr2", "chr3"], [3000, 2000, 1000], 2)
        store["variant_contig"][0] = 0
        contig = _resolve([store], "chr2")
        assert contig == vcz.Contig(id="chr2", length=2000, store_ids={"s0": "chr2"})

    def test_top_level_contig_without_variants(self):
        store1 = _contig_store(["chr1", "chr2"], [3000, 2000], 1)
        store2 = _contig_store(["chr1"], None, 0)
        contig = _resolve([store1, store2], "chr1")
        assert contig.store_ids == {"s0": "chr1", "s1": "chr1"}
        assert contig.length == 3000

    def test_top_level_contig_not_declared(self):
        store = _contig_store(["chr1", "chr2"], [3000, 2000], 0)
        store["variant_contig"][1] = 1
        with pytest.raises(ValueError, match="does not declare contig 'chr3'"):
            _resolve([store], "chr3")

    def test_different_names_without_top_level_contig(self):
        store1 = _contig_store(["chr20"], [2000], 0)
        store2 = _contig_store(["20"], None, 0)
        with pytest.raises(ValueError, match=r"chr20 \(s0\), 20 \(s1\)"):
            _resolve([store1, store2])

    def test_different_names_with_top_level_contig(self):
        store1 = _contig_store(["chr1", "chr20"], [1000, 2000], 1)
        store2 = _contig_store(["20"], None, 0)
        with pytest.warns(UserWarning, match=r"chr20 \(s0\), 20 \(s1\)"):
            contig = _resolve([store1, store2], "chr20")
        assert contig == vcz.Contig(
            id="chr20", length=2000, store_ids={"s0": "chr20", "s1": "20"}
        )

    def test_top_level_name_differs_from_all_stores(self):
        store = _contig_store(["chr2"], [2000], 0)
        with pytest.warns(UserWarning, match=r"Inferring contig chr20 .*chr2 \(s0\)"):
            contig = _resolve([store], "chr20")
        assert contig.id == "chr20"

    def test_store_contig(self):
        store1 = _contig_store(["chr1", "chr20"], [1000, 2000], 1)
        store2 = _contig_store(["19", "20"], [1000, 2000], 0)
        store2["variant_contig"][1] = 1
        with pytest.warns(UserWarning, match="Inferring contig chr20"):
            contig = _resolve([store1, store2], "chr20", [None, "20"])
        assert contig.store_ids == {"s0": "chr20", "s1": "20"}

    def test_store_contig_overrides_top_level(self):
        store = _contig_store(["chr1", "chr2"], [3000, 2000], 0)
        contig = _resolve([store], None, ["chr2"])
        assert contig == vcz.Contig(id="chr2", length=2000, store_ids={"s0": "chr2"})

    def test_store_contig_not_declared(self):
        store = _contig_store(["chr1"], [3000], 0)
        with pytest.raises(ValueError, match="not declared"):
            _resolve([store], None, ["chr2"])


class TestResolveSources:
    def test_contig_set_on_copies(self):
        store_a = _contig_store(["chr20"], [2000], 0)
        store_b = _contig_store(["20"], None, 0)
        source = config.Source(path=store_a, name="a")
        ancestral_state = config.AncestralState(path=store_b, field="x")
        with pytest.warns(UserWarning, match=r"chr20 \(a\), 20 \(ancestral_state\)"):
            resolved = vcz.resolve_sources([source], ancestral_state, "chr20")
        assert resolved.contig.id == "chr20"
        assert resolved.sources[0].contig == "chr20"
        assert resolved.ancestral_state.contig == "20"
        # The originals are unchanged
        assert source.contig is None
        assert ancestral_state.contig is None

    def test_explicit_contigs_used(self):
        store = _contig_store(["chr1", "chr2"], [3000, 2000], 0)
        source = config.Source(path=store, name="a", contig="chr2")
        resolved = vcz.resolve_sources([source], None, None)
        assert resolved.ancestral_state is None
        assert resolved.sources[0].contig == "chr2"


def _small_contig_stores():
    """Three single-contig stores, B and C sharing positions."""
    stores = []
    for genotypes, positions in [
        ([[0, 1], [1, 0], [1, 1]], [10, 20, 30]),
        ([[1, 0], [0, 1]], [10, 25]),
        ([[0, 0], [1, 1]], [10, 25]),
    ]:
        gt = np.array(genotypes, dtype=np.int8)[:, :, np.newaxis]
        num_sites = len(positions)
        store = helpers.make_sample_vcz(
            gt, positions, [["A", "T"]] * num_sites, ["A"] * num_sites, 1000
        )
        stores.append(store)
    return stores


class TestContigVariantRows:
    @pytest.mark.parametrize(
        ("contig_id", "rows"),
        [("A", slice(0, 3)), ("B", slice(3, 5)), ("C", slice(5, 7))],
    )
    def test_contigs(self, contig_id, rows):
        store = helpers.combine_contigs(_small_contig_stores(), ["A", "B", "C"], 2)
        assert vcz.contig_variant_rows(store, contig_id) == rows

    def test_contig_without_variants(self):
        store = _contig_store(["chr1", "chr2"], [3000, 2000], 1)
        assert vcz.contig_variant_rows(store, "chr1") == slice(0, 0)

    def test_contig_not_in_header(self):
        store = _contig_store(["chr1", "chr2"], [3000, 2000], 1)
        with pytest.raises(ValueError, match="not declared"):
            vcz.contig_variant_rows(store, "chr3")

    def test_not_contiguous(self):
        store = _contig_store(["chr1", "chr2"], [3000, 2000], 0, num_sites=3)
        store["variant_contig"][1] = 1
        with pytest.raises(ValueError, match="not contiguous"):
            vcz.contig_variant_rows(store, "chr1")


class TestMultiContigReaders:
    """Reading one contig of a multi-contig store matches a single-contig store."""

    @pytest.fixture
    def stores(self):
        singles = _small_contig_stores()
        combined = helpers.combine_contigs(singles, ["A", "B", "C"], 2)
        return singles, combined

    def _view_output(self, store, contig_id, **source_kwargs):
        source = config.Source(path=store, name="test", **source_kwargs)
        anc_state = config.AncestralState(path=store, field="variant_ancestral_allele")
        view = _view(source, anc_state, contig_id)
        variants = list(view.iter_genotypes())
        return view.positions, variants

    @pytest.mark.parametrize("index", [0, 1, 2])
    def test_multi_source_view(self, stores, index):
        singles, combined = stores
        contig_id = ["A", "B", "C"][index]
        positions, variants = self._view_output(combined, contig_id)
        single_positions, single_variants = self._view_output(singles[index], "1")
        np.testing.assert_array_equal(positions, single_positions)
        assert len(variants) == len(single_variants)
        for var, single_var in zip(variants, single_variants):
            assert var.position == single_var.position
            assert var.alleles == single_var.alleles
            np.testing.assert_array_equal(var.genotypes, single_var.genotypes)

    def test_filter_on_other_contig(self, stores):
        # C has the same positions as B, but the filter selects only C
        _, combined = stores
        positions, variants = self._view_output(combined, "B", include='CHROM="C"')
        assert len(positions) == 0
        assert len(variants) == 0

    def test_filter_on_contig(self, stores):
        singles, combined = stores
        positions, variants = self._view_output(combined, "B", include="POS>=20")
        single_positions, single_variants = self._view_output(singles[1], "1")
        np.testing.assert_array_equal(positions, single_positions[1:])
        assert len(variants) == 1
        np.testing.assert_array_equal(
            variants[0].genotypes, single_variants[1].genotypes
        )

    def _read_haplotypes(self, store, positions, contig_id):
        source = config.Source(path=store, name="test")
        ancestral_alleles = np.array(["A"] * len(positions))
        schedule = [("test", "sample_0", 0), ("test", "sample_1", 0)]
        reader = _haplotype_reader(
            {"test": source},
            positions,
            ancestral_alleles,
            contig_id,
            schedule=schedule,
        )
        haplotypes = []
        for _, sample_id, _ in schedule:
            haplotypes.append(reader._get_reader("test").read_haplotype(sample_id, 0))
        reader.shutdown()
        return np.array(haplotypes)

    @pytest.mark.parametrize("index", [0, 1, 2])
    def test_haplotype_reader(self, stores, index):
        singles, combined = stores
        positions = singles[index]["variant_position"][:]
        contig_id = ["A", "B", "C"][index]
        haplotypes = self._read_haplotypes(combined, positions, contig_id)
        single_haplotypes = self._read_haplotypes(singles[index], positions, "1")
        np.testing.assert_array_equal(haplotypes, single_haplotypes)


# ---------------------------------------------------------------------------
# HaplotypeReader
# ---------------------------------------------------------------------------


def _make_ancestor_and_sample_stores():
    """Build minimal ancestor and sample VCZ stores for HaplotypeReader tests."""
    positions = np.array([100, 200, 300], dtype=np.int32)
    # 2 ancestors: a0 = [0, 1, 0], a1 = [1, 0, 1]
    anc_gt = np.array([[[0], [1]], [[1], [0]], [[0], [1]]], dtype=np.int8)
    anc_store = helpers.make_ancestor_vcz(
        genotypes=anc_gt,
        positions=positions,
        alleles=np.array([["A", "T"], ["C", "G"], ["A", "C"]]),
        times=np.array([0.8, 0.6]),
        focal_positions=np.array([[100, -2], [300, -2]], dtype=np.int32),
        sequence_intervals=np.array([[100, 300]], dtype=np.int32),
    )

    # Sample store: 2 samples, haploid, at the same 3 positions
    # sample_0: A, G, C → gt [0, 1, 1]
    # sample_1: T, C, A → gt [1, 0, 0]
    sample_gt = np.array([[[0], [1]], [[1], [0]], [[1], [0]]], dtype=np.int8)

    sample_store = helpers.make_sample_vcz(
        genotypes=sample_gt,
        positions=positions,
        alleles=np.array([["A", "T"], ["C", "G"], ["A", "C"]]),
        ancestral_state=np.array(["A", "C", "A"]),
        sequence_length=1000,
    )
    source = config.Source(path=sample_store, name="test")
    anc_source = config.Source(
        path=anc_store, name="ancestors", sample_time="sample_time"
    )
    ancestral_alleles = np.asarray(anc_store["variant_allele"][:])[:, 0]
    return anc_store, sample_store, source, anc_source, positions, ancestral_alleles


class TestHaplotypeReader:
    def test_ancestor_haplotype(self):
        anc_store, sample_store, source, anc_source, positions, anc_alleles = (
            _make_ancestor_and_sample_stores()
        )
        schedule = [("ancestors", "a0", 0)]
        reader = _haplotype_reader(
            {"ancestors": anc_source, "test": source},
            positions,
            anc_alleles,
            schedule=schedule,
            contig_id="1",
        )
        # a0 has genotype [0, 1, 0]
        job = config.MatchJob(
            haplotype_index=1,
            source="ancestors",
            sample_id="a0",
            ploidy_index=0,
            time=0.8,
            start_position=100,
            end_position=300,
            group=1,
        )
        hap = reader.read_haplotype(job)
        np.testing.assert_array_equal(hap, [0, 1, 0])

    def test_ancestor_haplotype_second(self):
        anc_store, sample_store, source, anc_source, positions, anc_alleles = (
            _make_ancestor_and_sample_stores()
        )
        schedule = [("ancestors", "a1", 0)]
        reader = _haplotype_reader(
            {"ancestors": anc_source, "test": source},
            positions,
            anc_alleles,
            schedule=schedule,
            contig_id="1",
        )
        # a1 has genotype [1, 0, 1]
        job = config.MatchJob(
            haplotype_index=2,
            source="ancestors",
            sample_id="a1",
            ploidy_index=0,
            time=0.6,
            start_position=100,
            end_position=300,
            group=2,
        )
        hap = reader.read_haplotype(job)
        np.testing.assert_array_equal(hap, [1, 0, 1])

    def test_sample_haplotype_encoding(self):
        anc_store, sample_store, source, anc_source, positions, anc_alleles = (
            _make_ancestor_and_sample_stores()
        )
        schedule = [("test", "sample_0", 0)]
        reader = _haplotype_reader(
            {"ancestors": anc_source, "test": source},
            positions,
            anc_alleles,
            schedule=schedule,
            contig_id="1",
        )
        # sample_0: gt [0, 1, 1] → encoded [0=anc, 1=derived, 1=derived]
        job = config.MatchJob(
            haplotype_index=3,
            source="test",
            sample_id="sample_0",
            ploidy_index=0,
            time=0.0,
            start_position=100,
            end_position=300,
            group=3,
        )
        hap = reader.read_haplotype(job)
        np.testing.assert_array_equal(hap, [0, 1, 1])

    def test_sample_haplotype_second(self):
        anc_store, sample_store, source, anc_source, positions, anc_alleles = (
            _make_ancestor_and_sample_stores()
        )
        schedule = [("test", "sample_1", 0)]
        reader = _haplotype_reader(
            {"ancestors": anc_source, "test": source},
            positions,
            anc_alleles,
            schedule=schedule,
            contig_id="1",
        )
        # sample_1: gt [1, 0, 0] → encoded [1=derived, 0=anc, 0=anc]
        job = config.MatchJob(
            haplotype_index=4,
            source="test",
            sample_id="sample_1",
            ploidy_index=0,
            time=0.0,
            start_position=100,
            end_position=300,
            group=3,
        )
        hap = reader.read_haplotype(job)
        np.testing.assert_array_equal(hap, [1, 0, 0])

    def test_missing_genotype_encoded_as_minus_one(self):
        """Missing genotypes (-1 in call_genotype) should encode as -1."""

        positions = np.array([100, 200], dtype=np.int32)
        anc_store = helpers.make_ancestor_vcz(
            genotypes=np.array([[[0]], [[0]]], dtype=np.int8),
            positions=positions,
            alleles=np.array([["A", "T"], ["A", "T"]]),
            times=np.array([0.8]),
            focal_positions=np.array([[100]], dtype=np.int32),
            sequence_intervals=np.array([[100, 200]], dtype=np.int32),
        )
        # Sample with missing data at site 0
        sample_gt = np.array([[[-1]], [[0]]], dtype=np.int8)
        sample_store = helpers.make_sample_vcz(
            genotypes=sample_gt,
            positions=positions,
            alleles=np.array([["A", "T"], ["A", "T"]]),
            ancestral_state=np.array(["A", "A"]),
            sequence_length=1000,
        )
        source = config.Source(path=sample_store, name="test")
        anc_source = config.Source(
            path=anc_store, name="ancestors", sample_time="sample_time"
        )
        anc_alleles = np.asarray(anc_store["variant_allele"][:])[:, 0]
        schedule = [("test", "sample_0", 0)]
        reader = _haplotype_reader(
            {"ancestors": anc_source, "test": source},
            positions,
            anc_alleles,
            schedule=schedule,
            contig_id="1",
        )
        job = config.MatchJob(
            haplotype_index=2,
            source="test",
            sample_id="sample_0",
            ploidy_index=0,
            time=0.0,
            start_position=100,
            end_position=200,
            group=2,
        )
        hap = reader.read_haplotype(job)
        assert hap[0] == -1
        assert hap[1] == 0

    def test_multiple_sources(self):
        """HaplotypeReader handles multiple source names correctly."""

        positions = np.array([100, 200], dtype=np.int32)
        anc_store = helpers.make_ancestor_vcz(
            genotypes=np.array([[[0]], [[0]]], dtype=np.int8),
            positions=positions,
            alleles=np.array([["A", "T"], ["A", "T"]]),
            times=np.array([0.8]),
            focal_positions=np.array([[100]], dtype=np.int32),
            sequence_intervals=np.array([[100, 200]], dtype=np.int32),
        )
        # Two different sample stores
        store_a = helpers.make_sample_vcz(
            genotypes=np.array([[[0]], [[1]]], dtype=np.int8),
            positions=positions,
            alleles=np.array([["A", "T"], ["A", "T"]]),
            ancestral_state=np.array(["A", "A"]),
            sequence_length=1000,
        )
        store_b = helpers.make_sample_vcz(
            genotypes=np.array([[[1]], [[0]]], dtype=np.int8),
            positions=positions,
            alleles=np.array([["A", "T"], ["A", "T"]]),
            ancestral_state=np.array(["A", "A"]),
            sequence_length=1000,
        )
        sources = {
            "ancestors": config.Source(
                path=anc_store, name="ancestors", sample_time="sample_time"
            ),
            "src_a": config.Source(path=store_a, name="src_a"),
            "src_b": config.Source(path=store_b, name="src_b"),
        }
        anc_alleles = np.asarray(anc_store["variant_allele"][:])[:, 0]
        schedule = [("src_a", "sample_0", 0), ("src_b", "sample_0", 0)]
        reader = _haplotype_reader(
            sources, positions, anc_alleles, "1", schedule=schedule
        )

        job_a = config.MatchJob(
            haplotype_index=2,
            source="src_a",
            sample_id="sample_0",
            ploidy_index=0,
            time=0.0,
            start_position=100,
            end_position=200,
            group=2,
        )
        job_b = config.MatchJob(
            haplotype_index=3,
            source="src_b",
            sample_id="sample_0",
            ploidy_index=0,
            time=0.0,
            start_position=100,
            end_position=200,
            group=2,
        )
        hap_a = reader.read_haplotype(job_a)
        hap_b = reader.read_haplotype(job_b)
        np.testing.assert_array_equal(hap_a, [0, 1])
        np.testing.assert_array_equal(hap_b, [1, 0])

    def test_cache_size_mb_too_small(self):
        """HaplotypeReader raises ValueError when cache can't fit one chunk."""
        anc_store, sample_store, source, anc_source, positions, anc_alleles = (
            _make_ancestor_and_sample_stores()
        )
        with pytest.raises(ValueError, match="cannot fit a single chunk"):
            _haplotype_reader(
                {"ancestors": anc_source, "test": source},
                positions,
                anc_alleles,
                cache_size_mb=0,
                contig_id="1",
            )

    def test_no_schedule(self):
        """HaplotypeReader works when constructed without a schedule."""
        anc_store, sample_store, source, anc_source, positions, anc_alleles = (
            _make_ancestor_and_sample_stores()
        )
        reader = _haplotype_reader(
            {"ancestors": anc_source, "test": source},
            positions,
            anc_alleles,
            contig_id="1",
        )
        # Cache should have empty refcounts
        assert len(reader._cache._refcount) == 0

    def test_shutdown(self):
        """HaplotypeReader.shutdown() shuts down the cache executor."""
        anc_store, sample_store, source, anc_source, positions, anc_alleles = (
            _make_ancestor_and_sample_stores()
        )
        reader = _haplotype_reader(
            {"ancestors": anc_source, "test": source},
            positions,
            anc_alleles,
            contig_id="1",
        )
        reader.shutdown()

    def test_allele_mapper_property(self):
        """allele_mapper property returns an AlleleMapper instance."""
        anc_store, sample_store, source, anc_source, positions, anc_alleles = (
            _make_ancestor_and_sample_stores()
        )
        reader = _haplotype_reader(
            {"ancestors": anc_source, "test": source},
            positions,
            anc_alleles,
            contig_id="1",
        )
        assert isinstance(reader.allele_mapper, vcz.AlleleMapper)

    def test_reference_alleles_added_to_mapper(self):
        """Alleles given in reference_alleles are added after source alleles."""
        anc_store, sample_store, source, anc_source, positions, anc_alleles = (
            _make_ancestor_and_sample_stores()
        )
        reference_alleles = [["A", "T", "G"], ["C"], ["A", "C"]]
        reader = _haplotype_reader(
            {"ancestors": anc_source, "test": source},
            positions,
            anc_alleles,
            contig_id="1",
            reference_alleles=reference_alleles,
        )
        mapper = reader.allele_mapper
        assert mapper.lookup(0, "T") == 1
        assert mapper.lookup(0, "G") == 2
        assert mapper.num_alleles(0) == 3
        assert mapper.num_alleles(1) == 2
        assert mapper.num_alleles(2) == 2
        reader.shutdown()

    def test_get_num_alleles(self):
        """get_num_alleles returns per-site allele counts."""
        anc_store, sample_store, source, anc_source, positions, anc_alleles = (
            _make_ancestor_and_sample_stores()
        )
        reader = _haplotype_reader(
            {"ancestors": anc_source, "test": source},
            positions,
            anc_alleles,
            contig_id="1",
        )
        num_alleles = reader.get_num_alleles()
        assert num_alleles.shape == (len(positions),)
        assert num_alleles.dtype == np.uint64
        # Each site has at least 2 alleles (ancestral + 1 derived)
        assert np.all(num_alleles >= 2)


# ---------------------------------------------------------------------------
# VCZHaplotypeReader
# ---------------------------------------------------------------------------


def _make_cache_for_reader(reader, sample_ids, max_bytes=1024 * 1024):
    """Build a ScheduledCache for a VCZHaplotypeReader test.

    Each sample_id is scheduled for exactly one read at ploidy_index=0.
    """
    refcounts = {}
    chunk_order = []
    seen = set()
    for sid in sample_ids:
        chunk_idx = reader._chunk_for_sample(sid)
        key = (reader._source_name, chunk_idx)
        refcounts[key] = refcounts.get(key, 0) + 1
        if key not in seen:
            chunk_order.append(key)
            seen.add(key)
    cache = vcz.ScheduledCache(max_bytes, refcounts, chunk_order)
    cache.register_loader(reader._source_name, reader._do_load_chunk, reader.chunk_bytes)
    cache.start()
    return cache


class TestVCZHaplotypeReader:
    def test_ancestor_store_direct(self):
        """VCZHaplotypeReader reads ancestor haplotypes correctly."""
        anc_store, _, _, _, positions, anc_alleles = _make_ancestor_and_sample_stores()
        reader = vcz.VCZHaplotypeReader(
            anc_store,
            positions,
            anc_alleles,
            source_name="anc",
            cache=None,
            variants=_all_variants(anc_store),
        )
        cache = _make_cache_for_reader(reader, ["a0"])
        reader._cache = cache
        hap = reader.read_haplotype("a0", ploidy_index=0)
        np.testing.assert_array_equal(hap, [0, 1, 0])

    def test_sample_store_direct(self):
        """VCZHaplotypeReader reads and polarises sample haplotypes."""
        _, sample_store, _, _, positions, anc_alleles = (
            _make_ancestor_and_sample_stores()
        )
        reader = vcz.VCZHaplotypeReader(
            sample_store,
            positions,
            anc_alleles,
            source_name="test",
            cache=None,
            variants=_all_variants(sample_store),
        )
        cache = _make_cache_for_reader(reader, ["sample_0"])
        reader._cache = cache
        # sample_0: gt [0, 1, 1] → encoded [0, 1, 1]
        hap = reader.read_haplotype("sample_0", ploidy_index=0)
        np.testing.assert_array_equal(hap, [0, 1, 1])

    def test_cache_hit(self):
        """Two samples in the same chunk share a single load."""
        anc_store, sample_store, _, _, positions, anc_alleles = (
            _make_ancestor_and_sample_stores()
        )
        reader = vcz.VCZHaplotypeReader(
            sample_store,
            positions,
            anc_alleles,
            source_name="test",
            cache=None,
            variants=_all_variants(sample_store),
        )
        cache = _make_cache_for_reader(reader, ["sample_0", "sample_1"])
        reader._cache = cache
        reader.read_haplotype("sample_0")
        # Chunk is still alive (refcount=1 remaining)
        assert ("test", 0) in cache._chunks
        reader.read_haplotype("sample_1")
        # After last read, chunk is evicted (refcount=0)
        assert ("test", 0) not in cache._chunks
        cache.shutdown()

    def test_refcount_eviction(self):
        """Chunk is evicted exactly when its last scheduled read completes."""
        positions = np.array([100], dtype=np.int32)
        n_samples = 6
        gt = np.zeros((1, n_samples, 1), dtype=np.int8)
        sample_ids = np.array([f"sample_{i}" for i in range(n_samples)])
        sample_store = helpers.make_sample_vcz(
            genotypes=gt,
            positions=positions,
            alleles=np.array([["A", "T"]]),
            ancestral_state=np.array(["A"]),
            sequence_length=1000,
            sample_ids=sample_ids,
        )
        # Replace call_genotype with one that has small sample chunks
        del sample_store["call_genotype"]
        cg = sample_store.create_array(
            "call_genotype",
            data=gt,
            chunks=(1, 2, 1),
        )
        cg.attrs["_ARRAY_DIMENSIONS"] = ["variants", "samples", "ploidy"]
        anc_alleles = np.array(["A"])
        reader = vcz.VCZHaplotypeReader(
            sample_store,
            positions,
            anc_alleles,
            source_name="test",
            cache=None,
            variants=_all_variants(sample_store),
        )
        # Schedule: read one sample from each of the 3 chunks
        cache = _make_cache_for_reader(
            reader,
            ["sample_0", "sample_2", "sample_4"],
            max_bytes=1024 * 1024,
        )
        reader._cache = cache
        # Read from chunk 0 — evicted immediately (only 1 scheduled read)
        reader.read_haplotype("sample_0")
        assert ("test", 0) not in cache._chunks
        # Read from chunk 1
        reader.read_haplotype("sample_2")
        assert ("test", 1) not in cache._chunks
        # Read from chunk 2
        reader.read_haplotype("sample_4")
        assert ("test", 2) not in cache._chunks
        assert cache.total_bytes == 0

    def test_missing_genotype(self):
        """Missing genotypes encode as -1."""
        positions = np.array([100, 200], dtype=np.int32)
        gt = np.array([[[-1]], [[0]]], dtype=np.int8)
        sample_store = helpers.make_sample_vcz(
            genotypes=gt,
            positions=positions,
            alleles=np.array([["A", "T"], ["A", "T"]]),
            ancestral_state=np.array(["A", "A"]),
            sequence_length=1000,
        )
        anc_alleles = np.array(["A", "A"])
        reader = vcz.VCZHaplotypeReader(
            sample_store,
            positions,
            anc_alleles,
            source_name="test",
            cache=None,
            variants=_all_variants(sample_store),
        )
        cache = _make_cache_for_reader(reader, ["sample_0"])
        reader._cache = cache
        hap = reader.read_haplotype("sample_0")
        assert hap[0] == -1
        assert hap[1] == 0

    def test_samples_selection(self):
        """VCZHaplotypeReader respects samples_selection."""
        positions = np.array([100], dtype=np.int32)
        gt = np.array([[[0], [1], [0]]], dtype=np.int8)
        sample_ids = np.array(["sample_0", "sample_1", "sample_2"])
        sample_store = helpers.make_sample_vcz(
            genotypes=gt,
            positions=positions,
            alleles=np.array([["A", "T"]]),
            ancestral_state=np.array(["A"]),
            sequence_length=1000,
            sample_ids=sample_ids,
        )
        # Select only sample_1
        selection = np.array([1])
        anc_alleles = np.array(["A"])
        reader = vcz.VCZHaplotypeReader(
            sample_store,
            positions,
            anc_alleles,
            source_name="test",
            cache=None,
            samples_selection=selection,
            variants=_all_variants(sample_store),
        )
        cache = _make_cache_for_reader(reader, ["sample_1"])
        reader._cache = cache
        hap = reader.read_haplotype("sample_1")
        np.testing.assert_array_equal(hap, [1])

    def test_no_overlapping_positions(self):
        """Reader with no overlapping positions returns all -1."""
        # Source has positions 100, 200 but reference has 500, 600
        positions_src = np.array([100, 200], dtype=np.int32)
        positions_ref = np.array([500, 600], dtype=np.int32)
        gt = np.array([[[0]], [[1]]], dtype=np.int8)
        sample_store = helpers.make_sample_vcz(
            genotypes=gt,
            positions=positions_src,
            alleles=np.array([["A", "T"], ["A", "T"]]),
            ancestral_state=np.array(["A", "A"]),
            sequence_length=1000,
        )
        anc_alleles = np.array(["A", "A"])
        reader = vcz.VCZHaplotypeReader(
            sample_store,
            positions_ref,
            anc_alleles,
            source_name="test",
            cache=None,
            variants=_all_variants(sample_store),
        )
        assert reader._num_selected == 0
        # _precompute_allele_remap should return early
        reader._precompute_allele_remap()
        cache = _make_cache_for_reader(reader, ["sample_0"])
        reader._cache = cache
        hap = reader.read_haplotype("sample_0")
        np.testing.assert_array_equal(hap, [-1, -1])

    def test_variant_chunk_fully_skipped(self):
        """Variant chunks with no selected sites are skipped during load."""
        # 6 source variants with variant chunk size 2 → 3 variant chunks
        # Only position 500 matches reference → only chunk 2 has selected sites
        positions_src = np.array([100, 200, 300, 400, 500, 600], dtype=np.int32)
        positions_ref = np.array([500], dtype=np.int32)
        gt = np.zeros((6, 1, 1), dtype=np.int8)
        gt[4, 0, 0] = 1  # pos 500
        alleles = np.array([["A", "T"]] * 6)
        sample_store = helpers.make_sample_vcz(
            genotypes=gt,
            positions=positions_src,
            alleles=alleles,
            ancestral_state=np.array(["A"] * 6),
            sequence_length=1000,
        )
        # Force variant chunk size to 2
        del sample_store["call_genotype"]
        cg = sample_store.create_array(
            "call_genotype",
            data=gt,
            chunks=(2, 1, 1),
        )
        cg.attrs["_ARRAY_DIMENSIONS"] = ["variants", "samples", "ploidy"]
        anc_alleles = np.array(["A"])
        reader = vcz.VCZHaplotypeReader(
            sample_store,
            positions_ref,
            anc_alleles,
            source_name="test",
            cache=None,
            variants=_all_variants(sample_store),
        )
        # Only 1 of 3 variant chunks should be in _needed_vc
        assert len(reader._needed_vc) == 1
        cache = _make_cache_for_reader(reader, ["sample_0"])
        reader._cache = cache
        hap = reader.read_haplotype("sample_0")
        np.testing.assert_array_equal(hap, [1])


# ---------------------------------------------------------------------------
# ChunkCache
# ---------------------------------------------------------------------------


def _arr(n):
    """Return a zero-filled int8 array of exactly *n* bytes."""
    return np.arange(n, dtype=np.int8)


class TestScheduledCache:
    # --- Group 1: prime() and get() ---

    def test_prime_loads_chunks(self):
        data = _arr(10)
        cache = vcz.ScheduledCache(
            max_bytes=100,
            refcounts={("s", 0): 1},
            chunk_order=[("s", 0)],
        )
        cache.register_loader("s", lambda idx: data, chunk_bytes=10)
        cache.start()
        # get() blocks until prime delivers the chunk
        result = cache.get(("s", 0))
        np.testing.assert_array_equal(result, data)
        assert cache.total_bytes == 10
        cache.shutdown()

    def test_prime_fills_to_capacity(self):
        cache = vcz.ScheduledCache(
            max_bytes=25,
            refcounts={("s", 0): 1, ("s", 1): 1, ("s", 2): 1},
            chunk_order=[("s", 0), ("s", 1), ("s", 2)],
        )
        cache.register_loader("s", lambda idx: _arr(10), chunk_bytes=10)
        cache.start()
        # get() on chunk 1 ensures prime has finished
        cache.get(("s", 1))
        # 2 chunks fit (20 <= 25), 3rd would exceed (30 > 25)
        assert ("s", 0) in cache._chunks
        assert ("s", 1) in cache._chunks
        assert ("s", 2) not in cache._chunks
        assert cache.total_bytes == 20
        cache.shutdown()

    def test_get_returns_cached(self):
        call_count = [0]

        def loader(idx):
            call_count[0] += 1
            return _arr(10)

        cache = vcz.ScheduledCache(
            max_bytes=100,
            refcounts={("s", 0): 2},
            chunk_order=[("s", 0)],
        )
        cache.register_loader("s", loader, chunk_bytes=10)
        cache.start()
        cache.get(("s", 0))
        result = cache.get(("s", 0))
        assert call_count[0] == 1
        assert cache._hits + cache._misses == 2
        assert result is not None
        cache.shutdown()

    def test_get_waits_for_prime(self):
        """get() blocks until prime delivers the chunk."""
        cache = vcz.ScheduledCache(
            max_bytes=100,
            refcounts={("s", 0): 1},
            chunk_order=[("s", 0)],
        )
        cache.register_loader("s", lambda idx: _arr(10), chunk_bytes=10)
        cache.start()
        # get() should block until background prime loads it
        result = cache.get(("s", 0))
        assert result is not None
        cache.shutdown()

    def test_get_waits_for_readahead(self):
        """get() blocks until readahead delivers the chunk."""
        cache = vcz.ScheduledCache(
            max_bytes=10,
            refcounts={("s", 0): 1, ("s", 1): 1},
            chunk_order=[("s", 0), ("s", 1)],
        )
        cache.register_loader("s", lambda idx: _arr(10), chunk_bytes=10)
        cache.start()
        # Wait for prime to finish loading chunk 0
        cache.get(("s", 0))

        result = [None]

        def worker():
            result[0] = cache.get(("s", 1))

        t = threading.Thread(target=worker)
        t.start()
        time.sleep(0.05)
        # Evict chunk 0 — triggers readahead for chunk 1
        cache.record_read(("s", 0))
        t.join(timeout=5)
        assert result[0] is not None
        np.testing.assert_array_equal(result[0], _arr(10))
        cache.shutdown()

    # --- Group 2: record_read() ---

    def test_record_read_decrements_refcount(self):
        cache = vcz.ScheduledCache(
            max_bytes=100,
            refcounts={("s", 0): 3},
            chunk_order=[("s", 0)],
        )
        cache.register_loader("s", lambda idx: _arr(10), chunk_bytes=10)
        cache.start()
        cache.get(("s", 0))  # wait for prime
        cache.record_read(("s", 0))
        assert cache._refcount[("s", 0)] == 2
        assert ("s", 0) in cache._chunks
        cache.shutdown()

    def test_record_read_evicts_at_zero(self):
        cache = vcz.ScheduledCache(
            max_bytes=100,
            refcounts={("s", 0): 1},
            chunk_order=[("s", 0)],
        )
        cache.register_loader("s", lambda idx: _arr(10), chunk_bytes=10)
        cache.start()
        cache.get(("s", 0))  # wait for prime
        assert cache.total_bytes == 10
        cache.record_read(("s", 0))
        assert ("s", 0) not in cache._chunks
        assert cache.total_bytes == 0
        cache.shutdown()

    def test_record_read_multiple_chunks(self):
        cache = vcz.ScheduledCache(
            max_bytes=100,
            refcounts={("s", 0): 1, ("s", 1): 2},
            chunk_order=[("s", 0), ("s", 1)],
        )
        cache.register_loader("s", lambda idx: _arr(10), chunk_bytes=10)
        cache.start()
        cache.get(("s", 1))  # wait for prime to load both
        assert cache.total_bytes == 20

        cache.record_read(("s", 0))
        assert ("s", 0) not in cache._chunks
        assert ("s", 1) in cache._chunks
        assert cache.total_bytes == 10

        cache.record_read(("s", 1))
        assert ("s", 1) in cache._chunks  # refcount=1, not zero

        cache.record_read(("s", 1))
        assert ("s", 1) not in cache._chunks
        assert cache.total_bytes == 0
        cache.shutdown()

    # --- Group 3: read-ahead ---

    def test_readahead_triggers_on_eviction(self):
        loaded = set()

        def loader(idx):
            loaded.add(idx)
            return _arr(10)

        cache = vcz.ScheduledCache(
            max_bytes=15,
            refcounts={("s", 0): 1, ("s", 1): 1},
            chunk_order=[("s", 0), ("s", 1)],
        )
        cache.register_loader("s", loader, chunk_bytes=10)
        cache.start()
        cache.get(("s", 0))  # wait for prime
        assert 0 in loaded
        assert 1 not in loaded
        # Evict chunk 0 — should trigger readahead for chunk 1
        cache.record_read(("s", 0))
        time.sleep(0.2)
        assert 1 in loaded
        assert ("s", 1) in cache._chunks
        cache.shutdown()

    def test_readahead_respects_memory_limit(self):
        """Readahead does not fire when next chunk doesn't fit."""
        cache = vcz.ScheduledCache(
            max_bytes=15,
            refcounts={("s", 0): 2, ("s", 1): 1},
            chunk_order=[("s", 0), ("s", 1)],
        )
        loaded = set()

        def loader(idx):
            loaded.add(idx)
            return _arr(10)

        cache.register_loader("s", loader, chunk_bytes=10)
        cache.start()
        cache.get(("s", 0))  # wait for prime
        # Decrement but don't evict (refcount 2→1)
        cache.record_read(("s", 0))
        assert cache.total_bytes == 10
        # Readahead should not trigger: 10 + 10 > 15 and chunk 0 still alive
        time.sleep(0.05)
        assert 1 not in loaded
        cache.shutdown()

    def test_readahead_multi_eviction(self):
        """Large chunk needs multiple small evictions before it fits."""
        loaded = {}

        def loader_small(idx):
            loaded[("small", idx)] = True
            return _arr(10)

        def loader_big(idx):
            loaded[("big", idx)] = True
            return _arr(30)

        cache = vcz.ScheduledCache(
            max_bytes=35,
            refcounts={
                ("small", 0): 1,
                ("small", 1): 1,
                ("small", 2): 1,
                ("big", 0): 1,
            },
            chunk_order=[
                ("small", 0),
                ("small", 1),
                ("small", 2),
                ("big", 0),
            ],
        )
        cache.register_loader("small", loader_small, chunk_bytes=10)
        cache.register_loader("big", loader_big, chunk_bytes=30)
        cache.start()  # loads small 0,1,2 (30 bytes); big 0 won't fit
        cache.get(("small", 2))  # wait for prime
        assert cache.total_bytes == 30
        assert ("big", 0) not in cache._chunks

        # Evict small 0 → 20 bytes; big needs 30, still doesn't fit
        cache.record_read(("small", 0))
        time.sleep(0.1)
        assert ("big", 0) not in cache._chunks

        # Evict small 1 → 10 bytes; 10 + 30 > 35, still doesn't fit
        cache.record_read(("small", 1))
        time.sleep(0.1)
        assert ("big", 0) not in cache._chunks

        # Evict small 2 → 0 bytes; 0 + 30 <= 35, now it fits
        cache.record_read(("small", 2))
        time.sleep(0.2)
        assert ("big", 0) in cache._chunks
        cache.shutdown()
        assert cache.total_bytes == 30

    def test_readahead_skips_unregistered_source(self):
        cache = vcz.ScheduledCache(
            max_bytes=100,
            refcounts={("unknown", 0): 1, ("s", 0): 1},
            chunk_order=[("unknown", 0), ("s", 0)],
        )
        cache.register_loader("s", lambda idx: _arr(10), chunk_bytes=10)
        cache.start()
        cache.get(("s", 0))  # wait for prime
        # Skipped "unknown", loaded "s"
        assert ("s", 0) in cache._chunks
        assert ("unknown", 0) not in cache._chunks
        cache.shutdown()

    # --- Group 4: concurrent get() ---

    @pytest.mark.parametrize("fail", [False, True], ids=["success", "failure"])
    def test_concurrent_chunk_loading(self, monkeypatch, fail):
        key = ("s", 0)
        data = _arr(10)
        error = OSError("deliberate read failure")
        cache = vcz.ScheduledCache(100, {key: 2}, [key])
        waiting = threading.Semaphore(0)
        timed_out = threading.Semaphore(0)
        release_load = threading.Event()
        calls = []
        outcomes = []
        wait = cache._condition.wait

        def wait_for_chunk(timeout):
            # Treat the signal that loading has started as a reader timeout.
            waiting.release()
            assert wait(timeout=5)
            timed_out.release()
            return False

        def loader(idx):
            calls.append(idx)
            with cache._condition:
                cache._condition.notify_all()
            assert release_load.wait(timeout=5)
            if fail:
                raise error
            return data

        def read_chunk():
            try:
                outcomes.append(cache.get(key))
            except OSError as exc:
                outcomes.append(exc)

        monkeypatch.setattr(cache._condition, "wait", wait_for_chunk)
        cache.register_loader("s", loader, chunk_bytes=data.nbytes)
        readers = [threading.Thread(target=read_chunk, daemon=True) for _ in range(2)]
        try:
            try:
                for reader in readers:
                    reader.start()
                for _ in readers:
                    assert waiting.acquire(timeout=5)
                cache.start()
                for _ in readers:
                    assert timed_out.acquire(timeout=5)
            finally:
                # Each reader handles its timeout under the lock before publication.
                with cache._condition:
                    release_load.set()
                for reader in readers:
                    reader.join(timeout=5)

            assert all(not reader.is_alive() for reader in readers)
            assert len(outcomes) == len(readers)
            expected = error if fail else data
            assert all(outcome is expected for outcome in outcomes)
            if fail:
                with pytest.raises(OSError, match="deliberate read failure"):
                    cache.get(key)
            assert calls == [0]
            assert cache._pending_bytes == 0
            assert cache.total_bytes == (0 if fail else data.nbytes)
            if not fail:
                assert key not in cache._loads
        finally:
            cache.shutdown()

    def test_concurrent_get_waiters(self):
        """Multiple threads waiting for the same chunk all get it."""
        cache = vcz.ScheduledCache(
            max_bytes=10,
            refcounts={("s", 0): 1, ("s", 1): 3},
            chunk_order=[("s", 0), ("s", 1)],
        )
        cache.register_loader("s", lambda idx: _arr(10), chunk_bytes=10)
        cache.start()
        cache.get(("s", 0))  # wait for prime

        results = [None, None, None]

        def worker(i):
            results[i] = cache.get(("s", 1))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        time.sleep(0.05)
        # Evict chunk 0 → readahead loads chunk 1 → all waiters wake
        cache.record_read(("s", 0))
        for t in threads:
            t.join(timeout=5)
        for r in results:
            np.testing.assert_array_equal(r, _arr(10))
        cache.shutdown()

    # --- Group 5: shutdown ---

    def test_shutdown(self):
        cache = vcz.ScheduledCache(
            max_bytes=100,
            refcounts={},
            chunk_order=[],
        )
        cache.shutdown()

    # --- Group 6: bytes tracking ---

    def test_total_bytes_tracking(self):
        cache = vcz.ScheduledCache(
            max_bytes=100,
            refcounts={("s", 0): 1, ("s", 1): 1},
            chunk_order=[("s", 0), ("s", 1)],
        )
        cache.register_loader("s", lambda idx: _arr(30), chunk_bytes=30)
        cache.start()
        cache.get(("s", 1))  # wait for prime
        assert cache.total_bytes == 60
        cache.record_read(("s", 0))
        assert cache.total_bytes == 30
        cache.record_read(("s", 1))
        assert cache.total_bytes == 0

    # --- Group 7: deadlock prevention ---

    @pytest.mark.parametrize("fail", [False, True], ids=["success", "failure"])
    def test_memory_pressure_deadlock(self, fail):
        """A caller frees cache space and read-ahead skips the caller's chunk."""
        large = ("large", 0)
        requested = ("small", 0)
        later = ("small", 1)
        cache = vcz.ScheduledCache(
            max_bytes=100,
            refcounts={large: 1, requested: 1, later: 1},
            chunk_order=[large, requested, later],
        )
        data = _arr(10)
        error = OSError("deliberate read failure")
        release_load = threading.Event()
        later_started = threading.Event()
        calls = []
        results = []

        def loader(idx):
            calls.append(idx)
            if idx == requested[1]:
                assert release_load.wait(timeout=10)
                if fail:
                    raise error
                return data
            later_started.set()
            return _arr(10)

        def read_chunk():
            try:
                results.append(cache.get(requested))
            except OSError as exc:
                results.append(exc)

        cache.register_loader("large", lambda idx: _arr(100), chunk_bytes=100)
        cache.register_loader("small", loader, chunk_bytes=data.nbytes)
        reader = threading.Thread(target=read_chunk, daemon=True)
        try:
            cache.start()
            cache.get(large)  # Fill the cache before requesting the next chunk.
            reader.start()
            assert later_started.wait(timeout=5)
        finally:
            release_load.set()
            if reader.ident is not None:
                reader.join(timeout=5)
            cache.shutdown()

        assert not reader.is_alive()
        assert len(results) == 1
        assert results[0] is (error if fail else data)
        assert sorted(calls) == [0, 1]
        assert cache._pending_bytes == 0


class TestRegisterLoaderChunkBytes:
    """chunk_bytes is required — omitting it must be a TypeError."""

    def test_register_loader_requires_chunk_bytes(self):
        cache = vcz.ScheduledCache(
            max_bytes=100,
            refcounts={("s", 0): 1},
            chunk_order=[("s", 0)],
        )
        with pytest.raises(TypeError):
            cache.register_loader("s", lambda idx: _arr(10))

    def test_chunk_bytes_zero_still_accepted(self):
        """Explicitly passing 0 is allowed (small chunks)."""
        cache = vcz.ScheduledCache(
            max_bytes=100,
            refcounts={("s", 0): 1},
            chunk_order=[("s", 0)],
        )
        cache.register_loader("s", lambda idx: _arr(10), chunk_bytes=0)
        cache.start()
        result = cache.get(("s", 0))
        assert result is not None
        cache.shutdown()

    def test_large_chunk_bytes_blocks_worker(self):
        """A chunk whose estimated size exceeds the budget is not loaded
        until space is freed."""
        cache = vcz.ScheduledCache(
            max_bytes=20,
            refcounts={("s", 0): 1, ("big", 0): 1},
            chunk_order=[("s", 0), ("big", 0)],
        )
        cache.register_loader("s", lambda idx: _arr(10), chunk_bytes=10)
        cache.register_loader("big", lambda idx: _arr(10), chunk_bytes=30)
        cache.start()
        # Small chunk fits (10 <= 20)
        cache.get(("s", 0))
        assert ("s", 0) in cache._chunks
        # Big chunk can't fit (10 + 30 > 20), so it shouldn't be loaded yet
        time.sleep(0.1)
        assert ("big", 0) not in cache._chunks
        # Free the small chunk
        cache.record_read(("s", 0))
        # Now big chunk still can't fit (0 + 30 > 20), stays blocked
        time.sleep(0.1)
        assert ("big", 0) not in cache._chunks
        cache.shutdown()


# ---------------------------------------------------------------------------
# AlleleMapper
# ---------------------------------------------------------------------------


class TestAlleleMapper:
    def test_basic(self):
        """Ancestral allele is always code 0, first derived is 1."""
        m = vcz.AlleleMapper(2, [["A", "T"], ["C"]])
        assert m.lookup(0, "A") == 0
        assert m.lookup(0, "T") == 1
        # Idempotent
        assert m.lookup(0, "T") == 1
        assert m.lookup(0, "A") == 0
        assert m.num_alleles(0) == 2
        # Unknown allele returns -1
        assert m.lookup(0, "G") == -1

    def test_cross_source_distinct_codes(self):
        """Different derived alleles at the same site get distinct codes."""
        m = vcz.AlleleMapper(1, [["A", "T", "G", "C"]])
        assert m.lookup(0, "T") == 1
        assert m.lookup(0, "G") == 2
        assert m.lookup(0, "C") == 3
        assert m.num_alleles(0) == 4

    def test_site_alleles_array(self):
        m = vcz.AlleleMapper(2, [["A", "T"], ["C", "G", "T"]])
        arr = m.site_alleles_array()
        assert arr.shape[0] == 2
        assert arr.shape[1] >= 3  # site 1 has 3 alleles
        assert arr[0, 0] == "A"
        assert arr[0, 1] == "T"
        assert arr[1, 0] == "C"
        assert arr[1, 1] == "G"
        assert arr[1, 2] == "T"

    def test_ancestral_alleles(self):
        """ancestral_alleles returns column 0 of forward map."""
        m = vcz.AlleleMapper(3, [["A", "T"], ["C", "G"], ["G"]])
        anc = m.ancestral_alleles()
        assert list(anc) == ["A", "C", "G"]

    def test_forward_map_same_as_site_alleles_array(self):
        """forward_map returns the same data as site_alleles_array."""
        m = vcz.AlleleMapper(2, [["A", "T"], ["C", "G", "T"]])
        fm = m.forward_map()
        sa = m.site_alleles_array()
        np.testing.assert_array_equal(fm, sa)

    def test_decode_mutations(self):
        """decode_mutations maps codes to correct strings."""
        m = vcz.AlleleMapper(2, [["A", "T"], ["C", "G", "T"]])
        site_ids = np.array([0, 0, 1, 1], dtype=np.int32)
        codes = np.array([0, 1, 1, 2], dtype=np.int8)
        result = m.decode_mutations(site_ids, codes)
        np.testing.assert_array_equal(result, ["A", "T", "G", "T"])

    def test_encode_mutations(self):
        """encode_mutations maps strings to correct codes."""
        m = vcz.AlleleMapper(2, [["A", "T"], ["C", "G", "T"]])
        site_ids = np.array([0, 0, 1, 1], dtype=np.int32)
        alleles = np.array(["A", "T", "G", "T"])
        result = m.encode_mutations(site_ids, alleles)
        np.testing.assert_array_equal(result, [0, 1, 1, 2])

    def test_encode_decode_roundtrip(self):
        """encode_mutations round-trips with decode_mutations."""
        m = vcz.AlleleMapper(2, [["A", "T"], ["C", "G", "T"]])
        site_ids = np.array([0, 1, 1, 0], dtype=np.int32)
        codes = np.array([1, 0, 2, 0], dtype=np.int8)
        alleles = m.decode_mutations(site_ids, codes)
        encoded = m.encode_mutations(site_ids, alleles)
        np.testing.assert_array_equal(encoded, codes)


# ---------------------------------------------------------------------------
# Cached chunk shape and variant selection
# ---------------------------------------------------------------------------


class TestVariantSelection:
    def test_cached_chunk_shape(self):
        """Cached array is (num_selected, chunk_samples, ploidy), not full."""
        # 5 source variants, only 2 match reference positions
        positions_ref = np.array([200, 400], dtype=np.int32)
        positions_src = np.array([100, 200, 300, 400, 500], dtype=np.int32)
        gt = np.zeros((5, 2, 1), dtype=np.int8)
        alleles = np.array([["A", "T"]] * 5)
        store = helpers.make_sample_vcz(
            genotypes=gt,
            positions=positions_src,
            alleles=alleles,
            ancestral_state=np.array(["A"] * 5),
            sequence_length=1000,
        )
        anc_alleles = np.array(["A", "A"])
        reader = vcz.VCZHaplotypeReader(
            store,
            positions_ref,
            anc_alleles,
            source_name="test",
            cache=None,
            variants=_all_variants(store),
        )
        cache = _make_cache_for_reader(reader, ["sample_0", "sample_1"])
        reader._cache = cache
        reader.read_haplotype("sample_0")
        # Cache should have one entry with shape (2, 2, 1) not (5, 2, 1)
        cached = list(cache._chunks.values())[0]
        assert cached.shape == (2, 2, 1)

    def test_chunk_bytes_reflects_selected(self):
        """chunk_bytes uses num_selected, not total source variants."""
        positions_ref = np.array([200], dtype=np.int32)
        positions_src = np.array([100, 200, 300], dtype=np.int32)
        gt = np.zeros((3, 2, 1), dtype=np.int8)
        store = helpers.make_sample_vcz(
            genotypes=gt,
            positions=positions_src,
            alleles=np.array([["A", "T"]] * 3),
            ancestral_state=np.array(["A"] * 3),
            sequence_length=1000,
        )
        reader = vcz.VCZHaplotypeReader(
            store,
            positions_ref,
            np.array(["A"]),
            source_name="test",
            cache=None,
            variants=_all_variants(store),
        )
        # 1 selected * 2 samples * 1 ploidy * 1 byte = 2
        assert reader.chunk_bytes == 2

    def test_variant_chunks_skipped(self):
        """Store with many variants but few selected returns correct output."""
        # 10 source variants, only positions 300, 700 match reference
        positions_src = np.array(
            [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000], dtype=np.int32
        )
        positions_ref = np.array([300, 700], dtype=np.int32)
        # sample_0: allele 1 at pos 300, allele 0 at pos 700
        gt = np.zeros((10, 1, 1), dtype=np.int8)
        gt[2, 0, 0] = 1  # pos 300
        gt[6, 0, 0] = 0  # pos 700
        alleles = np.array([["A", "T"]] * 10)
        store = helpers.make_sample_vcz(
            genotypes=gt,
            positions=positions_src,
            alleles=alleles,
            ancestral_state=np.array(["A"] * 10),
            sequence_length=2000,
        )
        anc_alleles = np.array(["A", "A"])
        reader = vcz.VCZHaplotypeReader(
            store,
            positions_ref,
            anc_alleles,
            source_name="test",
            cache=None,
            variants=_all_variants(store),
        )
        cache = _make_cache_for_reader(reader, ["sample_0"])
        reader._cache = cache
        hap = reader.read_haplotype("sample_0")
        np.testing.assert_array_equal(hap, [1, 0])


class TestGetSiteAlleles:
    def test_facade_returns_alleles_after_reads(self):
        """get_site_alleles returns correct allele array after reads."""

        positions = np.array([100, 200], dtype=np.int32)
        # Source A: site 0 has alleles A/T, site 1 has A/G
        store_a = helpers.make_sample_vcz(
            genotypes=np.array([[[1]], [[1]]], dtype=np.int8),
            positions=positions,
            alleles=np.array([["A", "T"], ["A", "G"]]),
            ancestral_state=np.array(["A", "A"]),
            sequence_length=1000,
        )
        # Source B: site 0 has alleles A/C, site 1 has A/G
        store_b = helpers.make_sample_vcz(
            genotypes=np.array([[[1]], [[1]]], dtype=np.int8),
            positions=positions,
            alleles=np.array([["A", "C"], ["A", "G"]]),
            ancestral_state=np.array(["A", "A"]),
            sequence_length=1000,
        )
        sources = {
            "src_a": config.Source(path=store_a, name="src_a"),
            "src_b": config.Source(path=store_b, name="src_b"),
        }
        anc_alleles = np.array(["A", "A"])
        schedule = [("src_a", "sample_0", 0), ("src_b", "sample_0", 0)]
        reader = _haplotype_reader(
            sources, positions, anc_alleles, "1", schedule=schedule
        )

        # Read from both sources to trigger allele discovery
        job_a = config.MatchJob(
            haplotype_index=0,
            source="src_a",
            sample_id="sample_0",
            ploidy_index=0,
            time=0.0,
            start_position=100,
            end_position=200,
            group=0,
        )
        job_b = config.MatchJob(
            haplotype_index=1,
            source="src_b",
            sample_id="sample_0",
            ploidy_index=0,
            time=0.0,
            start_position=100,
            end_position=200,
            group=0,
        )
        reader.read_haplotype(job_a)
        reader.read_haplotype(job_b)

        alleles = reader.get_site_alleles()
        # Site 0: A (ancestral), T (from src_a), C (from src_b)
        assert alleles[0, 0] == "A"
        assert alleles[0, 1] == "T"
        assert alleles[0, 2] == "C"
        # Site 1: A (ancestral), G (from both sources — same code)
        assert alleles[1, 0] == "A"
        assert alleles[1, 1] == "G"


# ---------------------------------------------------------------------------
# MultiSourceView
# ---------------------------------------------------------------------------


class TestMultiSourceView:
    def _anc_state(self, store):

        return config.AncestralState(path=store, field="variant_ancestral_allele")

    def test_single_source_positions_and_alleles(self):

        store = helpers.make_sample_vcz(
            genotypes=np.array([[[0, 1]], [[1, 0]]], dtype=np.int8),
            positions=np.array([100, 200], dtype=np.int32),
            alleles=np.array([["A", "T"], ["C", "G"]]),
            ancestral_state=np.array(["A", "C"]),
            sequence_length=1000,
        )
        src = config.Source(path=store, name="s1")
        view = _view(src, self._anc_state(store), "1")

        assert view.num_sites == 2
        np.testing.assert_array_equal(view.positions, [100, 200])
        # Allele 0 = ancestral
        assert view.alleles[0, 0] == "A"
        assert view.alleles[0, 1] == "T"
        assert view.alleles[1, 0] == "C"
        assert view.alleles[1, 1] == "G"

    def test_multiple_sources_unified_positions(self):

        store_a = helpers.make_sample_vcz(
            genotypes=np.array([[[1]], [[0]]], dtype=np.int8),
            positions=np.array([100, 300], dtype=np.int32),
            alleles=np.array([["A", "T"], ["C", "G"]]),
            ancestral_state=np.array(["A", "C"]),
            sequence_length=1000,
            sample_ids=np.array(["s0"]),
        )
        store_b = helpers.make_sample_vcz(
            genotypes=np.array([[[0]], [[1]]], dtype=np.int8),
            positions=np.array([200, 300], dtype=np.int32),
            alleles=np.array([["A", "G"], ["C", "G"]]),
            ancestral_state=np.array(["A", "C"]),
            sequence_length=1000,
            sample_ids=np.array(["s1"]),
        )
        # Use store_a as ancestral state source (has pos 100, 300)
        # Also need pos 200 from store_b's ancestral state
        # Build combined annotation
        ann_store = helpers.make_sample_vcz(
            genotypes=np.zeros((3, 1, 1), dtype=np.int8),
            positions=np.array([100, 200, 300], dtype=np.int32),
            alleles=np.array([["A", "T"], ["A", "G"], ["C", "G"]]),
            ancestral_state=np.array(["A", "A", "C"]),
            sequence_length=1000,
        )

        anc = config.AncestralState(path=ann_store, field="variant_ancestral_allele")
        view = _view(
            [
                config.Source(path=store_a, name="a"),
                config.Source(path=store_b, name="b"),
            ],
            anc,
            "1",
        )

        assert view.num_sites == 3
        np.testing.assert_array_equal(view.positions, [100, 200, 300])
        # Verify multi-source behavior via iter_genotypes
        variants = list(view.iter_genotypes())
        assert len(variants) == 3
        # Site 100: only src a has it (1 hap = T→derived=1), src b missing
        np.testing.assert_array_equal(variants[0].genotypes, [1, -1])
        # Site 200: src a missing, src b has it (genotype 0=A=ancestral=0)
        np.testing.assert_array_equal(variants[1].genotypes, [-1, 0])
        # Site 300: both have it; src a=ref(C)=0, src b=alt(G)=1
        np.testing.assert_array_equal(variants[2].genotypes, [0, 1])

    def test_duplicate_positions_excluded(self):

        # Position 100 appears twice — should be excluded
        store = helpers.make_sample_vcz(
            genotypes=np.array([[[0]], [[1]], [[0]]], dtype=np.int8),
            positions=np.array([100, 100, 200], dtype=np.int32),
            alleles=np.array([["A", "T"], ["A", "T"], ["C", "G"]]),
            ancestral_state=np.array(["A", "A", "C"]),
            sequence_length=1000,
        )
        src = config.Source(path=store, name="s1")
        view = _view(src, self._anc_state(store), "1")

        assert view.num_sites == 1
        np.testing.assert_array_equal(view.positions, [200])

    def test_haplotypes_enumeration(self):

        store = helpers.make_sample_vcz(
            genotypes=np.array([[[0, 1], [1, 0]]], dtype=np.int8),
            positions=np.array([100], dtype=np.int32),
            alleles=np.array([["A", "T"]]),
            ancestral_state=np.array(["A"]),
            sequence_length=1000,
            sample_ids=np.array(["s0", "s1"]),
        )
        src = config.Source(path=store, name="s1")
        view = _view(src, self._anc_state(store), "1")

        haps = view.haplotypes()
        assert len(haps) == 4  # 2 samples * 2 ploidy
        assert haps[0] == ("s1", "s0", 0)
        assert haps[1] == ("s1", "s0", 1)
        assert haps[2] == ("s1", "s1", 0)
        assert haps[3] == ("s1", "s1", 1)
        assert view.num_haplotypes == 4

    def test_iter_genotypes_single_source(self):

        # 2 sites, 2 haploid samples
        store = helpers.make_sample_vcz(
            genotypes=np.array([[[0], [1]], [[1], [0]]], dtype=np.int8),
            positions=np.array([100, 200], dtype=np.int32),
            alleles=np.array([["A", "T"], ["C", "G"]]),
            ancestral_state=np.array(["A", "C"]),
            sequence_length=1000,
            sample_ids=np.array(["s0", "s1"]),
        )
        src = config.Source(path=store, name="s1")
        view = _view(src, self._anc_state(store), "1")

        rows = [v.genotypes for v in view.iter_genotypes()]
        assert len(rows) == 2
        # Site 0: s0=ref(A)=0, s1=alt(T)=1
        np.testing.assert_array_equal(rows[0], [0, 1])
        # Site 1: s0=alt(G)=1, s1=ref(C)=0
        np.testing.assert_array_equal(rows[1], [1, 0])

    def test_iter_genotypes_subset_positions(self):

        store = helpers.make_sample_vcz(
            genotypes=np.array([[[0], [1]], [[1], [0]], [[0], [0]]], dtype=np.int8),
            positions=np.array([100, 200, 300], dtype=np.int32),
            alleles=np.array([["A", "T"], ["C", "G"], ["A", "T"]]),
            ancestral_state=np.array(["A", "C", "A"]),
            sequence_length=1000,
            sample_ids=np.array(["s0", "s1"]),
        )
        src = config.Source(path=store, name="s1")
        view = _view(src, self._anc_state(store), "1")

        # Only request positions 100 and 300
        subset = np.array([100, 300], dtype=np.int32)
        rows = [v.genotypes for v in view.iter_genotypes(subset)]
        assert len(rows) == 2
        np.testing.assert_array_equal(rows[0], [0, 1])  # site 100
        np.testing.assert_array_equal(rows[1], [0, 0])  # site 300

    def test_iter_genotypes_missing_source(self):
        """Sources missing a site contribute -1 arrays."""

        store_a = helpers.make_sample_vcz(
            genotypes=np.array([[[1]]], dtype=np.int8),
            positions=np.array([100], dtype=np.int32),
            alleles=np.array([["A", "T"]]),
            ancestral_state=np.array(["A"]),
            sequence_length=1000,
            sample_ids=np.array(["s0"]),
        )
        store_b = helpers.make_sample_vcz(
            genotypes=np.array([[[1]]], dtype=np.int8),
            positions=np.array([200], dtype=np.int32),
            alleles=np.array([["C", "G"]]),
            ancestral_state=np.array(["C"]),
            sequence_length=1000,
            sample_ids=np.array(["s1"]),
        )
        ann_store = helpers.make_sample_vcz(
            genotypes=np.zeros((2, 1, 1), dtype=np.int8),
            positions=np.array([100, 200], dtype=np.int32),
            alleles=np.array([["A", "T"], ["C", "G"]]),
            ancestral_state=np.array(["A", "C"]),
            sequence_length=1000,
        )
        anc = config.AncestralState(path=ann_store, field="variant_ancestral_allele")
        view = _view(
            [
                config.Source(path=store_a, name="a"),
                config.Source(path=store_b, name="b"),
            ],
            anc,
            "1",
        )

        rows = [v.genotypes for v in view.iter_genotypes()]
        assert len(rows) == 2
        # Site 100: src_a has it (1 hap), src_b missing (-1)
        np.testing.assert_array_equal(rows[0], [1, -1])
        # Site 200: src_a missing (-1), src_b has it (1 hap)
        np.testing.assert_array_equal(rows[1], [-1, 1])

    def test_sample_selection_respected(self):

        store = helpers.make_sample_vcz(
            genotypes=np.array([[[0], [1], [1]]], dtype=np.int8),
            positions=np.array([100], dtype=np.int32),
            alleles=np.array([["A", "T"]]),
            ancestral_state=np.array(["A"]),
            sequence_length=1000,
            sample_ids=np.array(["s0", "s1", "s2"]),
        )
        # Select only s0 and s2
        src = config.Source(path=store, name="s1", samples="s0,s2")
        view = _view(src, self._anc_state(store), "1")

        assert view.num_haplotypes == 2
        rows = [v.genotypes for v in view.iter_genotypes()]
        assert len(rows) == 1
        np.testing.assert_array_equal(rows[0], [0, 1])

    def test_iter_genotypes_subset(self):
        store = helpers.make_sample_vcz(
            genotypes=np.array([[[0], [1]], [[1], [0]], [[0], [0]]], dtype=np.int8),
            positions=np.array([100, 200, 300], dtype=np.int32),
            alleles=np.array([["A", "T"], ["C", "G"], ["A", "T"]]),
            ancestral_state=np.array(["A", "C", "A"]),
            sequence_length=1000,
            sample_ids=np.array(["s0", "s1"]),
        )
        src = config.Source(path=store, name="s1")
        view = _view(src, self._anc_state(store), "1")

        subset = np.array([100, 300], dtype=np.int32)
        variants = list(view.iter_genotypes(subset))
        assert [v.position for v in variants] == [100, 300]
        np.testing.assert_array_equal(variants[0].genotypes, [0, 1])
        np.testing.assert_array_equal(variants[1].genotypes, [0, 0])
        assert variants[1].alleles == ("A", "T")

    def test_positions_in_intervals(self):

        store = helpers.make_sample_vcz(
            genotypes=np.array([[[0], [1]], [[1], [0]], [[0], [1]]], dtype=np.int8),
            positions=np.array([100, 200, 300], dtype=np.int32),
            alleles=np.array([["A", "T"], ["C", "G"], ["A", "T"]]),
            ancestral_state=np.array(["A", "C", "A"]),
            sequence_length=1000,
            sample_ids=np.array(["s0", "s1"]),
        )
        src = config.Source(path=store, name="s1")
        view = _view(src, self._anc_state(store), "1")

        # Only positions in [150, 350)
        pos = view.positions_in_intervals([[150, 350]])
        np.testing.assert_array_equal(pos, [200, 300])
        variants = list(view.iter_genotypes(pos))
        assert len(variants) == 2
        assert variants[0].position == 200.0
        assert variants[1].position == 300.0
        np.testing.assert_array_equal(variants[0].genotypes, [1, 0])
        np.testing.assert_array_equal(variants[1].genotypes, [0, 1])

    def test_filter_positions(self):

        store = helpers.make_sample_vcz(
            genotypes=np.array([[[0], [1]], [[1], [0]], [[0], [1]]], dtype=np.int8),
            positions=np.array([100, 200, 300], dtype=np.int32),
            alleles=np.array([["A", "T"], ["C", "G"], ["A", "T"]]),
            ancestral_state=np.array(["A", "C", "A"]),
            sequence_length=1000,
            sample_ids=np.array(["s0", "s1"]),
        )
        src = config.Source(path=store, name="s1")
        view = _view(src, self._anc_state(store), "1")

        # Exclude position 200
        pos = view.filter_positions(np.array([200]))
        np.testing.assert_array_equal(pos, [100, 300])
        variants = list(view.iter_genotypes(pos))
        assert len(variants) == 2
        assert variants[0].position == 100.0
        assert variants[1].position == 300.0

    def test_iter_genotypes_sample_identifiers(self):

        store_a = helpers.make_sample_vcz(
            genotypes=np.array([[[0], [1]]], dtype=np.int8),
            positions=np.array([100], dtype=np.int32),
            alleles=np.array([["A", "T"]]),
            ancestral_state=np.array(["A"]),
            sequence_length=1000,
            sample_ids=np.array(["s0", "s1"]),
        )
        ann_store = store_a
        anc = config.AncestralState(path=ann_store, field="variant_ancestral_allele")
        view = _view(
            [config.Source(path=store_a, name="src_a")],
            anc,
            "1",
        )

        # Reverse order: s1 first, then s0
        identifiers = [("src_a", "s1", 0), ("src_a", "s0", 0)]
        variants = list(view.iter_genotypes(sample_identifiers=identifiers))
        assert len(variants) == 1
        # Natural order: s0=0, s1=1 → reversed: s1=1, s0=0
        np.testing.assert_array_equal(variants[0].genotypes, [1, 0])

    def test_iter_genotypes_sample_identifiers_missing(self):
        """Unmatched identifiers get -1."""

        store = helpers.make_sample_vcz(
            genotypes=np.array([[[0], [1]]], dtype=np.int8),
            positions=np.array([100], dtype=np.int32),
            alleles=np.array([["A", "T"]]),
            ancestral_state=np.array(["A"]),
            sequence_length=1000,
            sample_ids=np.array(["s0", "s1"]),
        )
        src = config.Source(path=store, name="s1")
        view = _view(src, self._anc_state(store), "1")

        # Request s0 and a nonexistent sample
        identifiers = [("s1", "s0", 0), ("s1", "nonexistent", 0)]
        variants = list(view.iter_genotypes(sample_identifiers=identifiers))
        assert len(variants) == 1
        np.testing.assert_array_equal(variants[0].genotypes, [0, -1])

    def test_iter_genotypes_variant_alleles(self):
        """Variant.alleles tuple is correct."""

        store = helpers.make_sample_vcz(
            genotypes=np.array([[[0], [1]]], dtype=np.int8),
            positions=np.array([100], dtype=np.int32),
            alleles=np.array([["A", "T"]]),
            ancestral_state=np.array(["A"]),
            sequence_length=1000,
            sample_ids=np.array(["s0", "s1"]),
        )
        src = config.Source(path=store, name="s1")
        view = _view(src, self._anc_state(store), "1")

        variants = list(view.iter_genotypes())
        assert len(variants) == 1
        assert variants[0].alleles == ("A", "T")
        assert variants[0].position == 100.0

    def test_positions_in_intervals_and_filter(self):
        """positions_in_intervals and filter_positions compose."""

        store = helpers.make_sample_vcz(
            genotypes=np.array([[[0]], [[1]], [[0]], [[1]]], dtype=np.int8),
            positions=np.array([100, 200, 300, 400], dtype=np.int32),
            alleles=np.array([["A", "T"], ["C", "G"], ["A", "T"], ["C", "G"]]),
            ancestral_state=np.array(["A", "C", "A", "C"]),
            sequence_length=1000,
            sample_ids=np.array(["s0"]),
        )
        src = config.Source(path=store, name="s1")
        view = _view(src, self._anc_state(store), "1")

        # Interval [150, 450), then exclude 300
        pos = view.positions_in_intervals([[150, 450]])
        pos = view.filter_positions(np.array([300]), pos)
        np.testing.assert_array_equal(pos, [200, 400])
        variants = list(view.iter_genotypes(pos))
        assert len(variants) == 2
        assert variants[0].position == 200.0
        assert variants[1].position == 400.0


# ---------------------------------------------------------------------------
# Source variant selection, ancestral alleles and filtered views
# ---------------------------------------------------------------------------


def _store(positions, alleles, ancestral=None, genotypes=None, **kwargs):
    """A haploid sample store, by default with 2 samples carrying [0, 1]."""
    num_sites = len(positions)
    if genotypes is None:
        genotypes = [[0, 1]] * num_sites
    if ancestral is None:
        ancestral = [a[0] for a in alleles]
    max_alleles = max(len(a) for a in alleles)
    padded = [list(a) + [""] * (max_alleles - len(a)) for a in alleles]
    return helpers.make_sample_vcz(
        genotypes=np.array(genotypes, dtype=np.int8)[:, :, np.newaxis],
        positions=np.array(positions, dtype=np.int32),
        alleles=np.array(padded),
        ancestral_state=np.array(ancestral),
        sequence_length=10_000,
        **kwargs,
    )


def _select(store, contig_id="1", **filters):
    source = config.Source(path=store, name="src", contig=contig_id, **filters)
    return vcz.select_source_variants(store, source)


def _anc_field(store):
    return config.AncestralState(path=store, field="variant_ancestral_allele")


# A SNP and an indel at position 100, as at chr20:10031011 in 1kGP and SGDP
_SNP_INDEL_POSITIONS = [100, 100, 200]
_SNP_INDEL_ALLELES = [["A", "G"], ["ATTAAC", "A"], ["C", "T"]]


class TestSelectSourceVariants:
    def test_no_filters(self):
        store = _store([100, 200, 300], [["A", "T"]] * 3)
        variants = _select(store)
        np.testing.assert_array_equal(variants.rows, [0, 1, 2])
        np.testing.assert_array_equal(variants.positions, [100, 200, 300])
        assert variants.alleles.tolist() == [["A", "T"]] * 3

    def test_include(self):
        store = _store([100, 200, 300], [["A", "T"]] * 3)
        variants = _select(store, include="POS >= 200")
        np.testing.assert_array_equal(variants.rows, [1, 2])
        np.testing.assert_array_equal(variants.positions, [200, 300])

    def test_exclude(self):
        store = _store([100, 200, 300], [["A", "T"]] * 3)
        variants = _select(store, exclude="POS == 200")
        np.testing.assert_array_equal(variants.positions, [100, 300])

    def test_snp_filter_keeps_snp_at_indel_position(self):
        store = _store(_SNP_INDEL_POSITIONS, _SNP_INDEL_ALLELES)
        variants = _select(store, include='TYPE="snp"')
        np.testing.assert_array_equal(variants.rows, [0, 2])
        np.testing.assert_array_equal(variants.positions, [100, 200])
        assert variants.alleles[0].tolist() == ["A", "G"]

    def test_unfiltered_duplicates_dropped(self, caplog):
        store = _store(_SNP_INDEL_POSITIONS, _SNP_INDEL_ALLELES)
        with caplog.at_level(logging.INFO, logger="tsinfer"):
            variants = _select(store)
        np.testing.assert_array_equal(variants.rows, [2])
        assert "1 duplicate position" in caplog.text
        assert "2 at duplicate positions" in caplog.text

    def test_duplicates_remaining_after_filter_dropped(self):
        store = _store(
            [100, 100, 100, 200], [["A", "G"], ["A", "T"], ["AT", "A"], ["C", "T"]]
        )
        variants = _select(store, include='TYPE="snp"')
        np.testing.assert_array_equal(variants.positions, [200])

    def test_filter_selects_nothing(self):
        store = _store([100, 200], [["A", "T"]] * 2)
        variants = _select(store, include="POS > 1000")
        assert len(variants.rows) == 0
        assert len(variants.positions) == 0
        assert variants.alleles.shape == (0, 2)

    def test_regions(self):
        store = helpers.add_region_index(_store([100, 200, 300], [["A", "T"]] * 3))
        variants = _select(store, regions="1:150-250")
        np.testing.assert_array_equal(variants.positions, [200])

    def test_targets_complement(self):
        store = helpers.add_region_index(_store([100, 200, 300], [["A", "T"]] * 3))
        variants = _select(store, targets="^1:150-250")
        np.testing.assert_array_equal(variants.positions, [100, 300])

    def test_regions_and_include_across_chunks(self):
        positions = list(range(100, 1100, 100))
        store = _store(positions, [["A", "T"]] * 5 + [["AT", "A"]] * 5)
        helpers.rechunk_variants(store, 3)
        helpers.add_region_index(store)
        variants = _select(store, regions="1:250-950", include='TYPE="snp"')
        np.testing.assert_array_equal(variants.rows, [2, 3, 4])
        np.testing.assert_array_equal(variants.positions, [300, 400, 500])

    def test_per_sample_filter(self):
        store = _store(
            [100, 200, 300],
            [["A", "T"]] * 3,
            call_DP=np.array([[1, 1], [1, 9], [9, 9]], dtype=np.int32),
        )
        variants = _select(store, include="FMT/DP > 5")
        np.testing.assert_array_equal(variants.positions, [200, 300])

    def test_contig_of_multi_contig_store(self):
        singles = [
            _store([10, 20], [["A", "T"]] * 2),
            _store([10, 20, 30], [["C", "G"]] * 3),
        ]
        store = helpers.combine_contigs(singles, ["A", "B"], 2)
        variants = _select(store, contig_id="B", include="POS >= 20")
        np.testing.assert_array_equal(variants.rows, [3, 4])
        np.testing.assert_array_equal(variants.positions, [20, 30])
        assert variants.alleles[:, 0].tolist() == ["C", "C"]

    def test_filter_on_other_contig(self):
        singles = [_store([10], [["A", "T"]]), _store([10], [["C", "G"]])]
        store = helpers.combine_contigs(singles, ["A", "B"], 2)
        variants = _select(store, contig_id="A", include='CHROM="B"')
        assert len(variants.rows) == 0

    def _two_contig_store(self):
        singles = [
            _store([10, 20], [["A", "T"]] * 2),
            _store([10, 20, 30], [["C", "G"]] * 3),
        ]
        store = helpers.combine_contigs(singles, ["A", "B"], 2)
        return helpers.add_region_index(store)

    def test_regions_on_contig(self):
        store = self._two_contig_store()
        variants = _select(store, contig_id="B", regions="B:15-30")
        np.testing.assert_array_equal(variants.rows, [3, 4])

    def test_regions_on_other_contig(self):
        store = self._two_contig_store()
        variants = _select(store, contig_id="B", regions="A:1-30")
        assert len(variants.rows) == 0

    def test_targets_complement_on_contig(self):
        store = self._two_contig_store()
        variants = _select(store, contig_id="B", targets="^B:20")
        np.testing.assert_array_equal(variants.positions, [10, 30])


class TestResolveSamplesSelection:
    @pytest.fixture
    def store(self):
        return _store([100], [["A", "T"]], genotypes=[[0, 1, 0, 1]])

    def test_none(self, store):
        selection = vcz.resolve_samples_selection(store, None)
        np.testing.assert_array_equal(selection, [0, 1, 2, 3])

    def test_order_given(self, store):
        selection = vcz.resolve_samples_selection(store, "sample_2,sample_0")
        np.testing.assert_array_equal(selection, [2, 0])

    def test_complement(self, store):
        selection = vcz.resolve_samples_selection(store, "^sample_2,sample_0")
        np.testing.assert_array_equal(selection, [1, 3])

    def test_unknown_sample(self, store):
        with pytest.raises(ValueError, match="not_a_sample"):
            vcz.resolve_samples_selection(store, "sample_0,not_a_sample")


class TestLookupAncestralAlleles:
    def _lookup(self, ann, positions, is_reference=False, **filters):
        if is_reference:
            ancestral_state = config.AncestralState(
                path=ann, is_reference=True, contig="1", **filters
            )
        else:
            ancestral_state = config.AncestralState(
                path=ann, field="variant_ancestral_allele", contig="1", **filters
            )
        return vcz.lookup_ancestral_alleles(
            ancestral_state, np.array(positions, dtype=np.int32)
        )

    def test_single_rows(self):
        ann = _store([100, 200], [["A", "T"], ["C", "G"]], ancestral=["T", "G"])
        result = self._lookup(ann, [100, 200])
        assert result.alleles.tolist() == ["T", "G"]
        assert result.refs.tolist() == ["A", "C"]

    def test_no_annotation(self):
        ann = _store([100], [["A", "T"]], ancestral=["A"])
        result = self._lookup(ann, [50, 100, 150])
        assert result.alleles.tolist() == ["", "A", ""]
        assert result.refs.tolist() == ["", "A", ""]

    def test_no_positions(self):
        ann = _store([100], [["A", "T"]], ancestral=["A"])
        result = self._lookup(ann, [])
        assert result.alleles.tolist() == []
        assert result.refs.tolist() == []

    def test_missing_values_unknown(self, caplog):
        ann = _store(
            [100, 200, 300, 400], [["A", "T"]] * 4, ancestral=[".", "N", "", "T"]
        )
        with caplog.at_level(logging.INFO, logger="tsinfer"):
            result = self._lookup(ann, [100, 200, 300, 400])
        assert result.alleles.tolist() == ["", "", "", "T"]
        assert result.refs.tolist() == ["A", "A", "A", "A"]
        assert "3 with a missing ancestral state" in caplog.text

    def test_duplicates_raise(self):
        ann = _store([100, 100], [["C", "G"], ["C", "T"]], ancestral=["G", "T"])
        with pytest.raises(ValueError, match="more than one variant at 1 position"):
            self._lookup(ann, [100])

    def test_duplicates_at_unused_position_ignored(self):
        ann = _store(
            [100, 100, 200],
            [["C", "G"], ["C", "T"], ["A", "T"]],
            ancestral=["G", "T", "A"],
        )
        assert self._lookup(ann, [200]).alleles.tolist() == ["A"]

    def test_snp_filter_removes_duplicate(self):
        # As in the Ensembl annotation at GRCh37 20:10002611
        ann = _store(
            [100, 100, 200],
            [["ATTA", "A"], ["A", "G"], ["C", "T"]],
            ancestral=["ATTA", "A", "C"],
        )
        result = self._lookup(ann, [100, 200], include='TYPE="snp"')
        assert result.alleles.tolist() == ["A", "C"]
        assert result.refs.tolist() == ["A", "C"]

    def test_exclude_filter(self):
        ann = _store([100, 200], [["A", "T"]] * 2, ancestral=["T", "T"])
        result = self._lookup(ann, [100, 200], exclude="POS == 200")
        assert result.alleles.tolist() == ["T", ""]

    def test_regions_filter(self):
        ann = helpers.add_region_index(
            _store([100, 200, 300], [["A", "T"]] * 3, ancestral=["T"] * 3)
        )
        result = self._lookup(ann, [100, 200, 300], regions="1:150-250")
        assert result.alleles.tolist() == ["", "T", ""]

    def test_targets_filter(self):
        ann = helpers.add_region_index(
            _store([100, 200, 300], [["A", "T"]] * 3, ancestral=["T"] * 3)
        )
        result = self._lookup(ann, [100, 200, 300], targets="^1:200")
        assert result.alleles.tolist() == ["T", "", "T"]

    def test_is_reference(self):
        ann = _store([100, 100, 200], [["CAC", "C"], ["C", "T"], ["G", "A"]])
        result = self._lookup(ann, [100, 200], is_reference=True, include='TYPE="snp"')
        assert result.alleles.tolist() == ["C", "G"]

    def test_contig_of_multi_contig_store(self):
        singles = [
            _store([10, 20], [["A", "T"]] * 2, ancestral=["T", "T"]),
            _store([10, 20], [["A", "T"]] * 2, ancestral=["A", "A"]),
        ]
        ann = helpers.combine_contigs(singles, ["1", "2"], 1)
        assert self._lookup(ann, [10, 20]).alleles.tolist() == ["T", "T"]


class TestFilteredMultiSourceView:
    """MultiSourceView presents only the variants that pass source filters."""

    def _view(self, stores, ann=None, ann_filters=None, **filters):
        sources = [
            config.Source(path=store, name=f"s{j}", **filters.get(f"s{j}", {}))
            for j, store in enumerate(stores)
        ]
        if ann is None:
            ann = stores[0]
        if ann_filters is None:
            ann_filters = {}
        ancestral_state = config.AncestralState(
            path=ann, field="variant_ancestral_allele", **ann_filters
        )
        return _view(sources, ancestral_state, "1")

    def test_num_sites_reflects_filters(self):
        store = _store([100, 200, 300], [["A", "T"]] * 3)
        view = self._view([store], s0={"include": "POS >= 200"})
        assert view.num_sites == 2
        np.testing.assert_array_equal(view.positions, [200, 300])
        assert view.alleles.shape[0] == 2

    def test_snp_kept_at_indel_position_in_two_sources(self):
        stores = [
            _store(_SNP_INDEL_POSITIONS, _SNP_INDEL_ALLELES, sample_ids=["a0", "a1"]),
            _store(_SNP_INDEL_POSITIONS, _SNP_INDEL_ALLELES, sample_ids=["b0", "b1"]),
        ]
        snp = {"include": 'TYPE="snp"'}
        view = self._view(stores, ann_filters=snp, s0=snp, s1=snp)
        np.testing.assert_array_equal(view.positions, [100, 200])
        assert view.ancestral_alleles.tolist() == ["A", "C"]
        variants = list(view.iter_genotypes())
        assert variants[0].alleles == ("A", "G")
        np.testing.assert_array_equal(variants[0].genotypes, [0, 1, 0, 1])

    def test_filtered_alleles_not_in_allele_map(self):
        store = _store(_SNP_INDEL_POSITIONS, _SNP_INDEL_ALLELES)
        snp = {"include": 'TYPE="snp"'}
        view = self._view([store], ann_filters=snp, s0=snp)
        assert "ATTAAC" not in view.alleles.flatten().tolist()

    def test_unfiltered_duplicate_annotation_raises(self):
        store = _store(_SNP_INDEL_POSITIONS, _SNP_INDEL_ALLELES)
        with pytest.raises(ValueError, match="more than one variant"):
            self._view([store], s0={"include": 'TYPE="snp"'})

    def test_snp_given_snp_annotation_not_deletion(self):
        # GRCh37 20:10002611: sources have the SNP only; the Ensembl
        # annotation has a deletion and the SNP at the same position
        store = _store([100], [["A", "G"]])
        ann = _store([100, 100], [["ATTA", "A"], ["A", "G"]], ancestral=["ATTA", "A"])
        view = self._view([store], ann=ann, ann_filters={"include": 'TYPE="snp"'})
        assert view.ancestral_alleles.tolist() == ["A"]

    def test_ref_mismatch_with_annotation_raises(self):
        store = _store([100, 200], [["A", "G"], ["C", "T"]], sample_ids=["a0", "a1"])
        ann = _store([100, 200], [["A", "G"], ["G", "T"]], ancestral=["A", "T"])
        with pytest.raises(ValueError, match="REF allele mismatch at 1 site") as info:
            self._view([store], ann=ann)
        message = str(info.value)
        assert "position 200" in message
        assert "source 's0'" in message
        assert "'C'" in message
        assert "'G'" in message

    def test_ref_mismatch_names_first_source_with_site(self):
        store_a = _store([100], [["A", "G"]], sample_ids=["a0", "a1"])
        store_b = _store([100, 200], [["A", "G"], ["C", "T"]], sample_ids=["b0", "b1"])
        ann = _store([100, 200], [["A", "G"], ["T", "C"]], ancestral=["A", "T"])
        with pytest.raises(ValueError, match="source 's1' has REF 'C'"):
            self._view([store_a, store_b], ann=ann)

    def test_snp_and_indel_in_different_sources_raises(self):
        snps = _store([100, 200], [["A", "G"], ["C", "T"]], sample_ids=["a0", "a1"])
        indel = _store(
            [100, 200], [["ATTAAC", "A"], ["C", "T"]], sample_ids=["b0", "b1"]
        )
        with pytest.raises(ValueError, match="REF allele mismatch at 1 site") as info:
            self._view([snps, indel], ann=snps)
        message = str(info.value)
        assert "position 100" in message
        assert "source 's0' has REF 'A'" in message
        assert "source 's1' has REF 'ATTAAC'" in message

    def test_ref_mismatch_when_alleles_overlap_raises(self):
        # The indel's ALT equals the SNP's REF
        snps = _store([100], [["A", "G"]], sample_ids=["a0", "a1"])
        indel = _store([100], [["AT", "A"]], sample_ids=["b0", "b1"])
        with pytest.raises(ValueError, match="source 's1' has REF 'AT'"):
            self._view([snps, indel])

    def test_swapped_ref_and_alt_raises(self):
        store_a = _store([100], [["A", "T"]], sample_ids=["a0", "a1"])
        store_b = _store([100], [["T", "A"]], ancestral=["A"], sample_ids=["b0", "b1"])
        with pytest.raises(ValueError, match="source 's1' has REF 'T'"):
            self._view([store_a, store_b])

    def test_different_alt_alleles(self):
        store_a = _store([100], [["A", "T"]], sample_ids=["a0", "a1"])
        store_b = _store([100], [["A", "G"]], sample_ids=["b0", "b1"])
        view = self._view([store_a, store_b])
        np.testing.assert_array_equal(view.positions, [100])
        variants = list(view.iter_genotypes())
        assert variants[0].alleles == ("A", "T", "G")
        np.testing.assert_array_equal(variants[0].genotypes, [0, 1, 0, 2])

    def test_different_numbers_of_alt_alleles(self):
        store_a = _store([100], [["A", "T"]], sample_ids=["a0", "a1"])
        store_b = _store(
            [100], [["A", "G", "C"]], genotypes=[[2, 1]], sample_ids=["b0", "b1"]
        )
        view = self._view([store_a, store_b])
        variants = list(view.iter_genotypes())
        assert variants[0].alleles == ("A", "T", "G", "C")
        np.testing.assert_array_equal(variants[0].genotypes, [0, 1, 3, 2])

    def test_sources_filtered_differently(self):
        store_a = _store([100, 200], [["A", "T"]] * 2, sample_ids=["a0", "a1"])
        store_b = _store([100, 200], [["A", "T"]] * 2, sample_ids=["b0", "b1"])
        view = self._view([store_a, store_b], s0={"exclude": "POS == 200"})
        np.testing.assert_array_equal(view.positions, [100, 200])
        variants = list(view.iter_genotypes())
        np.testing.assert_array_equal(variants[0].genotypes, [0, 1, 0, 1])
        np.testing.assert_array_equal(variants[1].genotypes, [-1, -1, 0, 1])

    @pytest.mark.parametrize("ancestral", [".", "G", "N", ""])
    def test_ancestral_not_among_alleles_is_unknown(self, ancestral, caplog):
        store = _store([100, 200], [["A", "T"]] * 2, ancestral=["T", ancestral])
        with caplog.at_level(logging.INFO, logger="tsinfer"):
            view = self._view([store])
        assert view.ancestral_alleles.tolist() == ["T", ""]
        # Missing values are unknown before the among-alleles check
        expected = 1 if ancestral == "G" else 0
        assert f"{expected} site(s) with an ancestral allele that is not" in caplog.text
        variants = list(view.iter_genotypes())
        # Site 100 is polarised on T; at site 200 code 0 is unknown
        np.testing.assert_array_equal(variants[0].genotypes, [1, 0])
        assert variants[1].alleles == ("", "A", "T")
        np.testing.assert_array_equal(variants[1].genotypes, [1, 2])

    def test_ancestral_among_alleles_of_other_source(self):
        store_a = _store([100], [["A", "T"]], sample_ids=["a0", "a1"])
        store_b = _store([100], [["A", "G"]], sample_ids=["b0", "b1"])
        ann = _store([100], [["A", "G"]], ancestral=["G"])
        view = self._view([store_a, store_b], ann=ann)
        assert view.ancestral_alleles.tolist() == ["G"]
        variants = list(view.iter_genotypes())
        assert variants[0].alleles == ("G", "A", "T")
        np.testing.assert_array_equal(variants[0].genotypes, [1, 2, 1, 0])

    def test_ancestral_from_filtered_annotation_rows(self):
        store = _store([100], [["C", "T"]])
        ann = _store(
            [100, 100], [["CAC", "TAG"], ["C", "G", "T"]], ancestral=["TAC", "T"]
        )
        view = self._view([store], ann=ann, ann_filters={"include": 'TYPE="snp"'})
        assert view.ancestral_alleles.tolist() == ["T"]

    def test_external_annotation_missing_positions(self):
        store = _store([10, 20, 30], [["A", "T"]] * 3, ancestral=["", "", ""])
        ann = _store([10, 30], [["A", "T"]] * 2, ancestral=["A", "A"])
        view = self._view([store], ann=ann)
        assert view.ancestral_alleles.tolist() == ["A", "", "A"]

    def test_empty_view(self):
        store = _store([100, 200], [["A", "T"]] * 2)
        view = self._view([store], s0={"include": "POS > 1000"})
        assert view.num_sites == 0
        assert list(view.iter_genotypes()) == []

    def test_regions_filter(self):
        store = helpers.add_region_index(_store([100, 200, 300], [["A", "T"]] * 3))
        view = self._view([store], s0={"regions": "1:150-1000"})
        np.testing.assert_array_equal(view.positions, [200, 300])


class TestFilteredHaplotypeReader:
    """Matching reads only the variants that pass source filters."""

    def _read(self, sample_store, positions, sample_id="sample_0", **filters):
        positions = np.array(positions, dtype=np.int32)
        source = config.Source(path=sample_store, name="test", **filters)
        reader = _haplotype_reader(
            {"test": source},
            positions,
            np.array(["A"] * len(positions)),
            schedule=[("test", sample_id, 0)],
            contig_id="1",
        )
        job = config.MatchJob(
            haplotype_index=0,
            source="test",
            sample_id=sample_id,
            ploidy_index=0,
            time=0,
            start_position=0,
            end_position=10_000,
            group=0,
        )
        hap = reader.read_haplotype(job)
        reader.shutdown()
        return hap, reader

    def test_excluded_rows_missing(self):
        store = _store([100, 200, 300], [["A", "T"]] * 3, genotypes=[[1, 0]] * 3)
        hap, _ = self._read(store, [100, 200, 300], exclude="POS == 200")
        np.testing.assert_array_equal(hap, [1, -1, 1])

    def test_snp_row_used_at_indel_position(self):
        store = _store(
            [100, 100, 200],
            [["A", "G"], ["A", "AT"], ["A", "T"]],
            genotypes=[[1, 0], [0, 1], [1, 0]],
        )
        hap, reader = self._read(store, [100, 200], include='TYPE="snp"')
        np.testing.assert_array_equal(hap, [1, 1])
        site_alleles = reader.get_site_alleles()
        assert "AT" not in site_alleles.flatten().tolist()
        assert site_alleles[0, :2].tolist() == ["A", "G"]

    def test_unfiltered_duplicate_missing(self):
        store = _store(
            [100, 100, 200],
            [["A", "G"], ["A", "AT"], ["A", "T"]],
            genotypes=[[1, 0], [0, 1], [1, 0]],
        )
        hap, reader = self._read(store, [100, 200])
        np.testing.assert_array_equal(hap, [-1, 1])
        assert reader.get_num_alleles().tolist() == [1, 2]
