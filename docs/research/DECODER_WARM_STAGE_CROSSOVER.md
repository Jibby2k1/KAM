# The receiving stack explains the write's larger effect

At equal tokenwise strength, the jointly trained receiving stack
gets **0.00249 bits per byte more benefit** from the learned
first-block write than the no-append stack. Switching which
backbone supplies the input to the read matrix changes its
benefit by less than 0.00002 bits per byte across the full
simultaneous interval. In this experiment, the difference lies
in how the receiving stack uses the write.

| Matched-strength comparison | Gain (bits per byte) | Simultaneous 95% interval |
| --- | ---: | ---: |
| Joint versus no-append write source, averaged across recipients | +0.00000078 | [−0.00001443, +0.00001040] |
| Joint versus no-append receiving stack, averaged across sources | +0.00248953 | [+0.00112860, +0.00333262] |
| Source-by-recipient interaction | −0.00000245 | [−0.00000449, −0.00000019] |

The last interaction resolves statistically at the tested precision
and is about one thousandth the size of the receiving effect.
The actual gain from each write is measured against the receiving
stack's own unedited loss.

![The write-source curves are nearly flat, but the receiving stacks differ in their gain](../demo/decoder-warm-stage-crossover.png)

## What was crossed

For the same text and token positions, take each backbone's block-one
state and feed it through the same learned read and output basis.
That yields two write vectors at each token. Shorten both to the
smaller norm and apply each to each of the two receiving stacks.
The receiving backbone keeps its own base states, later blocks and
output table. This tests the write signal separately from what
processes it. The receiving effect includes the receiving site's
base residual and everything downstream, so it does not identify
a particular block or the final logit head.

The two average contributions add exactly to the diagonal contrast,
which switches both write source and receiving stack together.
Lean verifies this identity. A replay at unnormalized strength
gives the same qualitative result. HPG 55113104 completed all three
seeds on a university RTX PRO 6000. The 128 fresh audit hosts
exclude 1,360 earlier hosts and both original 48-host fit cohorts.
The bootstrap independently reproduces all three contrasts.
[Aggregate results](decoder-warm-stage-crossover-aggregate.json) · [Lean proof](DecoderWarmTransfer.lean) · [Axiom audit](DecoderWarmTransfer.audit) · [Previous transplant](DECODER_WARM_WRITE_TRANSFER.md)
