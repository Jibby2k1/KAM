# E171. Distal exact-mention accessibility on LAMBADA

Use the 384 source-locked, exact-normalized unique CIMeC author-development
passages, one passage per verified text component. The source panel is held
for this comparison. Its source selection uses no reader outcomes. Require
zero normalized exact text overlap against all original E164 test passages.
Book and author identities and potential pretrained exposure remain unknown.
The source receipt fixes raw source revision, selection, tokenizer, original
wire, held group/role map and exact widths before inference.

Run untouched E164 Llama and all six fixed KAM/dot E164 checkpoints, three
matched seeds. Use the exact E164 weights, loader, offline CUDA runtime,
SDPA, BF16 and teacher-forcing scorer. Run three equal-shape variants: full
ordinary causal access and two role-blinded distant key mask cells. All
variants retain identical original token IDs, position IDs, late context
keys and earlier gold subtokens. They vary only which registered old
positions are valid as keys. Keep fixed B8 by the original E164 width
buckets and use the same unformatted input and no BOS. The withheld
source target-locus/sham mapping is only consumed after score sealing.

The two removed positions sets are disjoint 1- or 2-token original
lexical spans with equal lengths and matched 16-token distance bins. Both
spans must be wholly earlier than the last 32 real context tokens in each
row. Exclusion applies at every Llama attention layer and the original dot
adapter hooks, after combining their fixed key masks with physical causality.
The fixed KAM residual at a given position routes a local hidden vector to
fixed experts. Its local computation has no direct token-key access. The
key availability intervention tests contribution through downstream carrier
states. It does not substitute tokens, and it differs from the prior source
qualification for word replacement. A sham is a geometry-matched non-target
span. Its semantic relevance is not established by matching geometry alone.

Require every frozen model to pass generated probes before any native read.
Audit exactly the retained and removed keys against an independent scalar
truth table including all-masked prepadded individual queries. A changed
blind span and unchanged original must give bitwise-identical vocabulary
logits while its keys are masked, with an unmasked positive control.
Perturb the two loci separately, permit no padding or unavailable future
gold influence, require finite hidden/target scores on all physical branches,
check original full against the stock path under the E164 numerical bound,
and compare gathered logits with dense head greedy predictions. Verify that
density is purely nominal and all later keys remain visible to each eligible
target query. Larger actual native masks need not be present in preflight.
Use 7 checkpoints on a single RTX PRO 6000 with a 50-minute/80 GiB admission
gate, 20% time headroom and 120 seconds closeout, 58-minute application guard
and a 60-minute physical allocation. Use two recorded synchronized timing
repeats after warmup in each count-only source bucket and arm, accounting
for B8 rounds and all three conditions. A failing admission keeps the wire
closed. Any later incomplete branch prevents grading.

Primary statistic is the untouched reader's mean paired target-minus-sham
word NLL. Gate requires +0.30 nats, conditional paired 95% interval lower
bound >0, target-minus-sham greedy exact-word accuracy ≤0 and untouched
full word accuracy ≥45%. Report absolute word accuracy, word NLL, subtoken
NLL and perplexities in all arms, along with target-minus-full and
sham-minus-full. Mechanistic secondary is
(KAM target-minus-sham) − (dot target-minus-sham), conditional on the three
matched fits. Report either direction under a practical 0.10-nat absolute
margin, conditional interval outside zero in its direction, and at least
two of three consistent paired signs. Cross 8,192 joint seed/source group
resamples for adapter contrasts and source-only paired resamples for
untouched, fixed seed 761337. Source groups are normalized unique texts.
Other metrics and strata are descriptive. The same selected contexts do
not support population-level causal claims or generalized architecture
ranking. No model output, token row, row ID or role assignment leaves
the scorer workspace. Keep all native rows unopened until generated
admission and arm scores sealed before opening the private source-role map.
