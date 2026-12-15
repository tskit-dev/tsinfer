---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.12
    jupytext_version: 1.9.1
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

:::{currentmodule} tsinfer
:::


(sec_inference)=

# Inference overview

The process of inferring a tree sequence from variation data is split into a
number of different steps. We first review the
{ref}`requirements <sec_inference_data_requirements>` for input data
and discuss how such data is {ref}`imported <sec_inference_import_samples>`
into `tsinfer`'s sample data format. We then outline the three
basic steps for inference:
{ref}`generating ancestors <sec_inference_generate_ancestors>`,
{ref}`matching ancestors <sec_inference_match_ancestors>` and
{ref}`matching samples <sec_inference_match_samples>`.


(sec_inference_data_requirements)=

## Data requirements

Input haplotype data for tskit must satisfy the following requirements:

- Data must be *phased*.
- For each site used for inference we must know the *ancestral state*. Note that
  this is not necessarily the same as the REF column from VCF, and ancestral states
  must be computed using some other method. Sites with unknown ancestral states can be
  specified, but are not used for inference; instead, the ancestral state is imputed.
- Only biallelic sites can be used for inference.
- Missing data can be included in the haplotypes using the value
  {data}`tskit.MISSING_DATA` (-1). The inferred tree sequence will have values
  imputed for the haplotypes at these sites.


(sec_inference_data_model)=

## Data model

The data model for `tsinfer` is tightly integrated with
`tskit`'s {ref}`data model <sec_data_model>`
and uses the same concepts throughout. The intermediate file formats and APIs
described here provide a bridge between this model and existing data sources. For
convenience, we provide a brief description of concepts needed for importing
data into `tsinfer` here. Please see the
[tskit documentation](https://tskit.dev/tskit/docs/stable/)
for more detailed information.


(sec_inference_data_model_individual)=

### Individual

In `tsinfer` an individual defines one of the subjects for which we have
genotype data. Individuals may have arbitrary ploidy levels (i.e. haploid,
diploid, tetraploid, etc.). Different individuals within a dataset can have
different ploidy levels. Note that this is equivalent to a "sample" in the
VCF Zarr input, whereas in tsinfer a "sample" is a single sequence within an
individual.

The tree sequence that you infer from your data will contain sample nodes
(i.e. genomes) that are linked to these individuals: the `tskit`
documentation provides more detail on the
{ref}`distinction between individuals and the genomes they contain<sec_nodes_or_individuals>`.


(sec_inference_data_model_sample)=

### Sample

Each individual is composed of one or more ``sample`` genomes, depending on their
ploidy. If an individual is diploid they have two samples, one each for the
maternal and paternal chromosome copies. More generally, a ``node`` refers
to a maternal or paternal chromosome that is either a sample, or an
ancestor of our samples.


(sec_inference_data_model_population)=

### Population

A population is some grouping of individuals. Populations principally
exist to allow us define metadata for groups of individuals (although
technically, population IDs are associated with samples).
Populations are specified by an `individuals_population` array in the
VCF zarr input, which is an index for each individual to the population
into an accompanying `populations_metadata` array.


(sec_inference_data_model_metadata)=

### Metadata

Metadata can be associated with populations and individuals in ``tsinfer``,
which results in this information being available in the final tree
sequence. Metadata allows us to incorporate extra information
that is not part of the basic data model; for example, we can record
the upstream ID of a given individual and their family relationships
with other individuals.

In `tsinfer`, metadata can be stored by providing a JSON encodable
mapping. This information is then stored as JSON, and embedded in the
final tree sequence object and can be recovered using the `tskit`
APIs. Metadata arrays are read from the VCF zarr input.


(sec_inference_import_samples)=

## Import samples data

In `tsinfer` we make several passes through the input sample haplotypes
in order to construct ancestors and to find copying paths for samples. To
do this efficiently we use [VCF Zarr](https://github.com/sgkit-dev/vcf-zarr-spec)
as input. This provides very fast access to genotype data, compressed using cutting-edge
[compression methods](http://numcodecs.readthedocs.io). The input sample haplotypes and related metadata are a fraction of the size of a compressed VCF and can be processed efficiently.

VCF can be converted to VCF Zarr by the (bio2zarr)[https://sgkit-dev.github.io/bio2zarr]
package. See the {ref}`quickstart <sec_quickstart>` for examples.


(sec_inference_generate_ancestors)=

## Generate ancestors

The first step in a `tsinfer` inference process is to generate a large
number of potential ancestors and to store these in an
ancestors file. The ancestors
file conventionally ends with `.ancestors`.

The ancestor generation algorithm is described in the Methods section of
[the original tsinfer paper](https://doi.org/10.1038/s41588-019-0483-y).

:::{todo}
Describe the ancestor generation algorithm in more detail here
:::

(sec_inference_match_ancestors_and_samples)=

## Matching ancestors & samples

After we have generated a set of potential ancestors and stored them in
an ancestors file, we then
run two matching steps. First we match the ancestors against each
other to generate an "ancestors tree sequence", then we match the samples
against this ancestors tree sequence to generate the final result.

In both matching stages, we can set parameters that adjust the
behaviour of the matching algorithm, in particular the `path_compression`
setting, and the `recombination_rate` and `mismatch_ratio` parameters.
The latter two only need to be specified if you wish to allow multiple
mutations to occur at a single site (i.e. breaking the infinite sites model
of mutation). Note, however, that multiple mutations are useful not only to
show true recurrent or back mutations in the evolutionary history of a
site, but also to represent errors in sequencing etc. which cause the
distribution of variation to fit poorly to the marginal tree at that site.
Hence, if there is error in your dataset, you may wish to experiment with
these settings to obtain optimal results.

(sec_inference_recombination_and_mismatch)=

### Recombination and mismatch

The `recombination_rate` parameter is either a floating point value giving a
single rate ({math}`\rho`) per unit length of genome, used to calculate the
genetic distance between adjacent sites, or an {class}`msprime.RateMap` object
(whose `.get_cumulative_mass` method provides the genetic distances instead).
The genetic distances are then used to derive an array of probabilities of
recombination between adjacent sites, ({math}`r`) used when assessing the relative
likelihood that a mismatch (and hence an extra mutation) may be responsible
for some patterns of variation at a site.

The `mismatch_ratio` parameter is only relevant if a recombination rate has
been provided. It is used to adjust the balance of recombination to multiple
mutations at a site. More specifically, a single probability of mismatch is
used for all sites, which is calculated from the median genetic distance between
inference sites, such that for conventional (small) distances, the probability of
a mismatch is approximately equal to the probability of recombination multiplied
by the `mismatch_ratio`. In other words, a mismatch ratio of 2 makes a recurrent
mutation two times more likely than a recombination event to explain why an
otherwise closely matching ancestral haplotype does not match at a particular site.
Setting a high `mismatch_ratio` therefore results in tree sequences with more
recurrent mutations and fewer recombinations (and edges). Setting a low value
results in tree sequences with more recombination events and edges, and fewer
mutations. In the limit, as the mismatch_ratio tends to zero, only one mutation
will be inferred per variable site. This is the default behaviour if no
`recombination_rate` is given or if there is only one inference site.
Alternatively, if `recombination_rate` is set, `mismatch_ratio` defaults to
1, which has been shown to give reasonable results in simulated inference of
human-like data with error.  As a rough guide, such simulations recommend
mismatch ratios between 1e-3 and 1e3.

(sec_inference_path_compression)=

### Path compression

The `path_compression` setting is used to further minimise recombination events
by looking for *shared recombination breakpoints*. A shared
breakpoint exists if a set of children share a breakpoint in the same position,
and they also have identical parents to the left of the breakpoint and identical
parents to the right of the breakpoint. Rather than supposing that these
children experienced multiple identical recombination events in parallel, we can
reduce the number of ancestral recombination events by postulating a "synthetic
ancestor" with this breakpoint, existing at a slightly older point
in time, from whom all the children are descended at this genomic position. We
call the algorithm used to implement this addition to the ancestral copying
paths, "path compression".

(sec_inference_match_ancestors)=

## Match ancestors

Matching ancestors is dependent on the time allocated to each ancestor; an
ancestor can only copy from any older ancestor. For each ancestor,
we find a copying path through older ancestors using a Li & Stephens
hidden Markov model. This determines, at each site, which older ancestor
the current ancestor copies from, allowing for both recombination
(switching between ancestors) and mismatch (mutations).

:::{todo}
Schematic of the ancestors copying process.
:::

The copying path for each ancestor then describes its ancestry at every
point in the sequence: from a genealogical perspective, we know its
parent node. This information is encoded precisely as an
{ref}`edge <sec_edge_table_definition>` in a {ref}`tree sequence <sec_data_model>`.
Thus, we refer to the output of this step as the "ancestors tree sequence",
which is conventionally stored in a file ending with `.ancestors.trees`.

(sec_inference_match_samples)=

## Match samples

The final phase of a `tsinfer` inference consists of a number steps:

1. The first (and usually most time-consuming) is to find copying paths
   for our sample haplotypes through the ancestors. Each copying path
   corresponds to a set of tree sequence edges in precisely the same
   way as for ancestors, and the path compression algorithm can be equally
   applied here.

2. As we only use a subset of the available sites for inference
   (excluding by default any sites that are fixed, singletons, or where the ancestral
   state is unknown) we then place mutations on the inferred trees in order to
   represent the information at these sites. This is done using
   {meth}`tskit.Tree.map_mutations`.

3. Post-process the final tree sequence to
    a. modify the oldest ancestors in the tree sequence, in particular, by
       taking the single "grand MRCA" containing entirely ancestral states
       that `tsinfer` uses to provide a baseline ancestor for the matching
       algorithm, and splitting it into separate ancestral genomic fragments.
    b. remove topology at positions before the first site and one genomic unit
       after the last site, to avoid extrapolating genealogical patterns into
       regions for which we have no data.
    c. remove ancestral paths that do not lead to any of the samples by
       {meth}`simplifying <tskit.TreeSequence.simplify>` the final output. When
       simplifying, we keep non-branching ("unary") nodes, as they indicate
       ancestors which we have actively inferred, and
       for technical reasons keeping unary ancestors can also lead to better
       compression. Note that this means that not every internal node in the
       inferred tree sequence will correspond to a coalescent event.

:::{todo}
    1. Describe path compression here and above in the ancestors
       section
    2. Describe the structure of the output tree sequences; how the
       nodes are mapped, what the time values mean, etc.
:::

## Experimental breakpoint resolution

Raw match edges record the first and last site positions at which a
copying switch has equal likelihood with the rest of that path fixed.
To experiment with shared placements, call the resolver on raw match
output before splitting roots, clipping, simplifying or augmenting sites.

```python
from tsinfer import breakpoints

raw = tsinfer.match(cfg)
resolved = breakpoints.resolve_breakpoints(raw, strategy="shared")
result = tsinfer.post_process(resolved, cfg)
```

This opt-in experiment targets one continuous match interval. It keeps
a central marker of each segment fixed, so neighbouring switches cannot
pass each other. It stops at a site where the two parents disagree or
one lacks an incoming edge. These restrictions also protect ancestral
haplotypes and missing observations. Only the original matching panel
is considered when interpreting the recorded bounds. The procedure
does not refit the HMM after moving other paths.

The default strategy groups intervals with a common site and uses
the median original call clipped to their intersection. It minimizes
the number of distinct positions for the resulting switch intervals.
Unrelated paths can share a coordinate. This is a compression criterion
and gives no evidence that the switches represent a common historical
event. Use `strategy="pair"` to require the same unordered parent pair
or `strategy="middle"` for independent midpoints in marker order.

A nonuniform genetic map can leave very few equal-likelihood alternatives.
The experimental `extend=True` option ignores the original likelihood
bounds and retains the parent availability and allele checks. This can
change the path likelihood. If any edge moves, the output records fixed
bounds at the chosen coordinates. Retain the original match for comparisons.
The default inference pipeline does not run this step.
