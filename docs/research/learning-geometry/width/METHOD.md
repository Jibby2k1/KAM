# What changes when two embedding tables share a byte code?

Every input byte selects a row from a 256 × d code matrix. A learned d × 32 projection turns it into a vector for the decoder. An independent projection maps the output codes to the 256 classifiers. **Sharing** ties the two code matrices. **Separation** starts the matrices at identical values and updates them independently. Only the tie changes in each matched comparison. The shared gradient sums the input and output contributions. AdamW then acts on that sum. This experiment includes both the learning consequences of that constraint and its effect on the set of attainable models.

| Width d | Shared weights | Separate weights | Weights saved by sharing |
|---|---:|---:|---:|
| 10 | 26,572 | 29,132 | 2,560 |
| 18 | 29,132 | 33,740 | 4,608 |

Each count includes 23,372 decoder weights, 64d projection weights and either 256d or 512d byte-code weights. Fixed padding makes matrix product shapes identical across widths. The earlier comparison held total weight count constant by giving the shared design more width. This comparison holds width constant and lets tying remove exactly one code matrix.

## Which models were compared?

Each of the four seeds has eight primary fits spanning two widths, two code choices and two queries. The earlier separate-10 and shared-18 results supply 16 of these fits. The other 16 complete the comparison. All start with the same ten active code directions, same effective input and output tables and same decoder weights within seed. At width 18, eight additional random code directions have zero initial projection rows. Those rows can learn on the first update.

A further 16 fits test sensitivity to this choice. Both width-18 designs start with all 18 directions active, with projection entry variances adjusted from 1/10 to 1/18 for inputs and 1/960 to 1/1,728 for outputs. Compare these models to each other within each seed. Their starting predictions need only match within this check.

The causal decoder uses two width-32 blocks with four heads, SwiGLU hidden size 75, sinusoidal positions, no dropout and no external memory. The KAM intervention applies SiLU to the projected query in each head and rescales to its original norm. Dot uses that original projected query directly. Key and value processing is unchanged. The study tests this query component, with no claim about a complete memory system.

## Training and panels

All weights learn jointly from scratch, using float32 AdamW with learning rate 0.001 and weight decay 0.01. Seeds 7631–7634 each permute the same 131,072 training windows from the previously used WikiText-103 raw corpus (Salesforce, Wikipedia text, CC BY-SA 3.0). Each update has 32 article-bounded windows of 128 next-byte targets. Evaluate at 2,048 updates (8,388,608 targets) and continue without a restart to 4,096 (16,777,216). No checkpoint selection.

The primary test panel has 1,272,448 targets across 61 WikiText articles. Transfer has 1,186,944 targets from the last 128 targets of each of 9,273 windows across 128 Congressional Research Service reports via EveryCRSReport. Neither panel is fresh. Each example conditions on the first byte and predicts the next 128 causally. Loss is total held bits divided by total targets, averaged across seeds. Byte perplexity is two raised to this average.

## How to read the comparison

* Sharing savings equal separate loss minus shared loss for one width and one query. Positive means sharing helped.
* KAM gain equals dot loss minus nonlinear loss for one width and one sharing choice. Positive means the nonlinear query helped.
* Interaction equals KAM gain with separate codes minus KAM gain with shared codes. Equivalently, it is the sharing savings for dot minus the sharing savings for KAM. Negative means sharing improved the nonlinear query's relative standing.
* Widening savings equal width-10 loss minus width-18 loss, holding code choice and query fixed.

For each query the old difference, separate 10 minus shared 18, can be reached in two ways. First tie at 10, then widen the shared model. Or first widen the separate model, then tie at 18. Averaging the two paths gives an exact sum of mean sharing savings and mean widening savings. We verify this identity for every seed and paired bootstrap draw. Width-specific estimates remain the primary tests.

With PCG64 seed 76350 draw 20,000 resamples per panel. Resample seeds and document groups independently with replacement. Keep all cells and ages paired, and recompute the sampled byte denominator. Intervals are pointwise 95% percentiles. Paired seed-only t intervals with three degrees of freedom show sensitivity to the small number of fits. These intervals describe the two opened panels and the chosen training design. No adjustment for inspecting multiple comparisons.

The prespecified rule requires both checkpoints' intervals entirely above +0.005 bits per byte for a useful effect or below −0.005 for an adverse one. Equivalence needs both intervals wholly within ±0.005. Other results remain unresolved. For a KAM win every paired seed must also favor KAM at both checkpoints. The full-start comparison is a sensitivity check.

## Representation check

Normalize each effective table by its Frobenius norm and concatenate their columns. Measure the fraction of the resulting squared singular values outside the top ten. A shared code at width d caps the joint rank at d. Separate codes permit joint rank up to 2d. This diagnostic measures use of representation space, without attributing performance changes to particular directions.

![Joint dimensionality during training](geometry.png)
