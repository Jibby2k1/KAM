# E170. Matched live-token selector transfer on LAMBADA

Compare the exact six saved final checkpoints from the PG-19 continuation.
Corrected PG-19 validation locked the common step at 1,024 before its own test
and the fixed-endpoint comparison used the same step. Use soft-linear and
top-four-linear fits with the same three paired seeds 731201, 731211, 731221,
four live-token residual hooks and 2,170,880 trained parameters. The
pretrained Llama 3 8B Instruct weights and tokenizer are unchanged. Stage
reads the original six fit and validation/test identity hashes and verifies
the registered state before any LAMBADA held wire access. No re-training or
LAMBADA checkpoint selection.

Use the exact closed E164 LAMBADA wire, original 5,153-row ID/target split,
absent BOS and wrapper, B8 and identical width buckets. Use the E164 decoder,
absolute valid-token positions, uncached BF16 SDPA with explicit Boolean
causal/padding key masks, gathered vocabulary logits and FP32 reduction.
The original adapter source explicitly combines its inherited fixed key
mask with causality before scores and after top-k selection. Preserve its
FP32 explicit score computation, both policies and ties as implemented.
Both arms instantiate the original dense experimental geometry. A result
here does not estimate speed for sparse serving. The PG-19 evaluation itself
forced Flash on its different geometry. No exact cross-benchmark numerical
parity is assumed.

Full-context word accuracy (all teacher-forced target subtokens greedy),
word NLL and target-token NLL are mandatory. Reuse the sealed untouched
E164 row scores for descriptive orientation only, with runtime, source,
shape and base-loader equivalence checked against the frozen receipt.
Do not let untouched rows select options. Book identity and exact PG-19
or base-pretraining exposure overlap are unverified. E164's other fixed
memory/dot adapters are separate architecture comparisons.

Allow a secondary last32 key access cell only if the original hooks under
both policies pass the generated CPU exact fixture and six actual CUDA
checkpoints pass generated bitwise hidden-prefix mutation, future-gold,
pad-exclusion and full positive controls. Apply it to all six or none.
Keep the physical carrier, positions and allowed teacher-forced prior
target subtokens identical. A known local numerical probe failure skips
last32 for all and records why before the held wire opens. Resource
admission can also skip optional last32 while admitting full. A full
causal/numerical or budget failure aborts before any held read. Preflight
uses only public shape counts and generated tokens. Use one RTX PRO 6000,
Torch 2.8.0+cu128, Transformers 5.14.0, tokenizers 0.22.2, synchronous warm
and two kept times per active bucket and condition, 20% projection headroom
and 120 seconds closeout. Cap all-in projection at 50 minutes and allocated
and reserved memory at 80 GiB. On-cluster application guard 58 minutes and
physical wall 60 minutes. Measure timing as diagnostic.

Report per-seed and across-pair means, word/token NLL and perplexities,
exact word and subtoken accuracies and single-/multi-subtoken sensitivity.
The previously sealed same fit-independent base score is descriptive.
Use the same E164 exact-normalized duplicate components, 8,192 paired
crossed seed/component bootstrap draws, seed 640173. Condition on this
released LAMBADA panel and the three fitted pairs. Treat full hard-minus-soft
word accuracy as primary, with +2 percentage points, conditional lower
bound >0 and 2 of 3 positive seed signs as a practical win. Symmetric
negative rule for the opposite direction. Report both NLL scales and the
historical 1% relative token perplexity threshold as secondary without
allowing it to substitute for the primary. If admitted, report local and
full-minus-local counterpart metrics separately. No inference causal claim
about book identity or effects of additional fit exposure without an
initial-checkpoint contrast. Seal all rows before joining component IDs or
the descriptive untreated reference. Export only aggregate and public
provenance.
