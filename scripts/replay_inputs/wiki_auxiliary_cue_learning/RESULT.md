# Giving the same words more training weight taught cue use, with a cost

The extra loss taught the small WikiText models to use an earlier repeated word. With widened dot attention and a recurrent front, training on the visible cue lowered clean held word loss by **0.02145 nats per target byte** compared with training on an equal-width edit that erased the cue. The same change increased sensitivity to an older cue in the six-byte front as well. The recurrent state at the target carried almost none of that sensitivity in a direct state swap, and ordinary next-byte loss rose **0.09598 nats per byte** at the registered auxiliary weight. These results localize a pretraining tradeoff in this model and regime.

[Experimental design](METHODS.md) · [Prespecified criteria](FIT_PROTOCOL.md) · [Learning figure](../../../docs/demo/media/wiki-auxiliary-cue-learning.png)

## What the models learned

The same 54 from-scratch fits cross two fronts, widened dot and two KAM score maps, three objective modes and three matched seeds. Paired runs share the unedited next-byte tape, training order, auxiliary target bytes and optimizer updates. Each fit consumed 16,777,216 ordinary labels plus the same 32,768 auxiliary draws. The fresh test has 996 repeated-word targets from 128 separately qualified WikiText articles. A target edit erases an earlier occurrence of the target word while preserving the recent text. A sham edits a different earlier word at a comparable distance.

| Final held word loss, nats per target byte ↓ | Clean | Older cue erased | Matched sham |
| --- | ---: | ---: | ---: |
| Widened dot with GRU, ordinary loss | 2.11143 | 2.11281 | 2.11135 |
| Widened dot with GRU, extra loss on the erased view | 2.04772 | 2.04825 | 2.04767 |
| Widened dot with GRU, extra loss on the intact view | 2.02627 | 2.05422 | 2.02686 |
| Prefix-only word cache | 0.73262 | 1.55766 | 0.73313 |

The intact-minus-erased training contrast in cue sensitivity was **+0.02677 [0.02241, 0.03113]** with the GRU and **+0.02209 [0.01216, 0.03202]** with the six-byte front. Cue sensitivity is the loss after erasing the earlier cue minus the loss after the sham edit. Brackets are paired 95% intervals across three seeds. Both fronts feed a full causal attention stack. The six-byte front limits only the input mixer at each position, so the downstream stack can still read the earlier word.

The word cache mixes five-byte counts with literal older words recovered from the visible prefix. Validation fixed the mixture weight before the fresh cohort was evaluated. Its cue effect was **+0.82453** nats per target byte. The held cohort is selected for exact repeated words and the cache uses a different model and fit budget. These numbers measure accessible information on this lexical task.

## Which mechanism and loss gates passed?

- The registered whole-word interaction was **+0.00468 [−0.00133, +0.01069]** nats per target byte for widened dot, with all three seed differences positive. The fixed-seed, whole-article resampling interval was **[+0.00292, +0.00647]**. The mean exceeded the registered +0.003 floor and the required seed interval crossed zero. The gate failed. The interaction at 1,024 updates was +0.00041. The secondary first-byte interaction reached **+0.00387 [+0.00256, +0.00517]** nats per first byte. The historical whole-word interaction was **+0.00507 [−0.00115, +0.01129]**.
- The clean-word gate passed. The intact-minus-erased loss change was **−0.02145 [−0.02730, −0.01561]**. At the read positions for the target, restoring the clean GRU contribution to the edited input changed loss by **+1.493 [−4.931, +7.917] millionths of a nat per byte**, with a favorable rescue defined as a decrease. The reverse substitution changed it by **+0.098 [−0.325, +0.521] millionths**. The preregistered recovery directions failed. The mean clean-to-edited displacement at those positions was about **one ten-millionth** of the mean projected state norm. These swaps cover the target positions and leave older positions intact.
- The ordinary next-byte gate failed. On the ordinary historical test, the widened-dot GRU moved from **1.79229** to **1.88827 nats per byte** when adding the intact-cue objective, a paired increase of **+0.09598 [+0.07934, +0.11262]** against a +0.015 tolerance. Adding the erased-cue objective also increased ordinary loss to **1.88573**. This compares the fixed 0.25 weight and the tested run length.
- With the intact-cue objective and GRU, isolated norm-preserving SiLU Q/K changed the cue effect relative to identity KAM by **−0.00241 [−0.02924, +0.02442]**. The fresh whole-word recurrent interaction was **+0.00527 [−0.00513, +0.01567]** with identity KAM and **+0.00458 [−0.03826, +0.04743]** with SiLU. Wider score intervals leave a benefit unresolved.

The measured change is a shift toward older literal cues during the observed training schedule. Calling that shift better pretraining would require held ordinary loss to improve as well. The decisive architectural comparison is whether a carried state or a separately addressable write supplies the useful information under matched objectives. The swap at the target tests one of those paths. [Loss decomposition and Lean proofs](MATHEMATICS.md) · [Full-state traces and a source-versus-later replay](state_geometry/RESULT.md)

On an unselected, disjoint group of ordinary articles, a prefix-calibrated version of the same cache lowered full-byte loss against the count baseline. [Ordinary-byte result and proof](ordinary_cache/RESULT.md) · [Transfer to frozen dot and KAM models](neural_cache/RESULT.md) · [Joint pretraining on an additional held role](joint_fit/RESULT.md)

## Verification and reproduction

HiPerGator jobs 54312359, 54312535 and 54312713 verified training-cue preparation, fresh source qualification and the cache. Fixture array 54312631, fit array 54312633 and held array 54312634 all exited successfully. The fits used UF DSI L4 GPUs. Each model had 45,818–45,900 stored trainable parameters and logged 17.4–31.7 seconds of optimizer time. The inference comparisons pair recipe and target exposure.

The [aggregate archive](rows.safe.json.gz) contains no target strings or fitted state. Run `python report.py rows.safe.json.gz summary.safe.json` to replay the integrity checks and compute intervals and gates, then `python plot.py summary.safe.json cache.safe.json figure.png` to generate the figure. The staged fit inputs are pinned in [SOURCE.sha256](SOURCE.sha256). The [methods](METHODS.md) link to source qualification and the exact cache algorithm.
