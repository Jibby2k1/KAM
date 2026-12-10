# The learned write depends on the backbone it trained with

A write learned during full-decoder continuation had a **0.00249
bits-per-byte larger effect in its jointly trained backbone** than
when transplanted into the matched no-append backbone. All three
paired seeds agreed on the direction. The transplant had no
resolved benefit over either the unedited no-append backbone or
a signed-permutation sham at the same tokenwise norm. The
prespecified transfer gate missed.

| Full-strength contrast | Gain (bits per byte) | Simultaneous 95% interval |
| --- | ---: | ---: |
| Write in no-append backbone | −0.00034 | [−0.00301, +0.00311] |
| Write in jointly trained backbone | +0.00215 | [−0.00035, +0.00646] |
| Joint minus no-append write effect | +0.00249 | [+0.00105, +0.00349] |
| Write versus sham in no-append backbone | −0.00021 | [−0.00380, +0.00354] |
| Write versus sham in jointly trained backbone | +0.00222 | [−0.00064, +0.00663] |

![The learned write has a larger effect in its own jointly trained backbone](../demo/decoder-warm-write-transfer.png)

The two backbones start from the same archived optimizer state and
see the same 1,024 continuation batches within seed. Both are
frozen for this test. We apply the same learned first-block read
matrix and fixed output basis in both backbones. The recipient
uses its own first-block states to compute the write. The sham
applies a fixed signed permutation to each token's write and
keeps its norm. Lean verifies that norm equality and the exact
decomposition of end-to-end gain into the backbone-only shift,
the transplanted write effect, and the difference of write effects.
[Lean source](DecoderWarmTransfer.lean) · [Axiom audit](DecoderWarmTransfer.audit)

On these audit windows, the jointly trained backbone without
its write loses 0.00203 bits per byte relative to the no-append
backbone. Adding its write recovers 0.00215, yielding a net
point gain of 0.00012. Those component point estimates help
interpret the resolved backbone-by-write contrast. Neither
standalone write gain clears the simultaneous interval family.
The observed dependence can arise from changes in the states
feeding the write, in how later blocks use it, or both.

Job 55112427 completed all three seeds on a university RTX PRO 6000.
The 128 new fit-audit hosts exclude the 1,232 previously used
hosts and both original 48-host cohorts. The five prespecified
intervals use 20,000 paired seed and host draws and agree under two
aggregation orders. A CPU fixture reproduces the original archived
joint and ablated scores on eight windows and verifies equal sham
norms. No external publisher or reserved holdout was scored.
[Aggregate results](decoder-warm-write-transfer-aggregate.json) · [CPU fixture](decoder-warm-transfer-fixture.json) · [Matched training experiment](DECODER_WARM_JOINT.md)
