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
Select candidate copying ancestors from focal alleles.

The reference must be the complete raw, ancestor-only tree sequence from
matching all inferred ancestors at all inference sites with one ancestor source
and using sample_time as node time. Load it after the last ancestor group and
before inserting query samples. Path compression preserves mutation assignments.
Partial checkpoints, arbitrary external references and post-processed trees
are outside this contract.

The ancestor builder forces focal alleles to be derived and only permits
derived consensus calls at sites strictly older than the ancestor. Consequently,
each site's focal ancestor is its oldest mutation-bearing node, even when
mutation times are unknown or younger mutations recur at the site.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import tskit

from . import vcz


@dataclasses.dataclass(frozen=True)
class FocalAncestors:
    """Frequency-filtered ancestors and their encoded seeds, ordered by node ID."""

    node_ids: np.ndarray
    seed_sites: np.ndarray
    seed_allele_codes: np.ndarray


@dataclasses.dataclass(frozen=True)
class ActiveAncestors:
    """Ancestors whose leftmost focal allele is carried by one query haplotype."""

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
    """Select seeds carried by a query encoded with the same allele mapper."""
    calls = h[eligible_ancestors.seed_sites]
    active = calls == eligible_ancestors.seed_allele_codes
    return ActiveAncestors(
        node_ids=eligible_ancestors.node_ids[active],
        seed_sites=eligible_ancestors.seed_sites[active],
    )
